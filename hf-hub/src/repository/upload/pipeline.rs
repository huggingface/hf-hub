//! Streamed multi-commit pipeline backing [`HFRepository::upload_folder`].
//!
//! Mirrors `huggingface_hub`'s upload pipeline: add operations are pulled from a stream, classified via
//! the `preupload` endpoint in chunks (sending only each file's size and first 512 bytes), and grouped into
//! adaptively-sized batches. Sealing a batch starts its LFS files' xet upload in the background, so the
//! coordinator classifies and uploads the next batch while a committer waits for the previous one and
//! commits it. xet computes each LFS file's sha256 while chunking (one read per file), or only its Xet hash
//! for files the Hub classifies as "xet" (Xet V2 repos); files whose content matches the remote, and files
//! the Hub ignores, are dropped before committing. A small
//! folder lands as a single commit; a large one as several commits. Remote deletes ride the final commit, split
//! over several commits when long, so an upload that fails midway never deletes anything (`huggingface_hub`
//! instead sends them with the first commit, which it can because it walks the whole folder first). With `create_pr`,
//! the pull request is opened right before the first commit and every commit targets its `refs/pr/N` ref.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use futures::channel::mpsc;
use futures::stream::BoxStream;
use futures::{FutureExt, SinkExt, StreamExt, TryStreamExt};
use globset::GlobSet;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use xet::xet_session::{Sha256Policy, XetFileInfo};

use super::walk::compile_patterns;
use super::{
    CreateCommitParams, LargeFileOid, PreuploadFileInfo, UploadMode, UploadOperationsParams, git_blob_sha1,
    prepare_sample, uploaded_gitignore,
};
use crate::constants;
use crate::error::{HFError, HFResult, NotFoundContext};
use crate::progress::{EmitEvent, Progress, ProgressEvent, ProgressHandler, UploadEvent};
use crate::repository::{
    AddSource, CommitInfo, CommitOperation, HFRepository, RepoTreeEntry, RepoType, UploadOperation,
};
use crate::retry::RetryConfig;

pub(super) type UploadOperationStream = BoxStream<'static, HFResult<UploadOperation>>;

/// Files classified per `preupload` call.
const PREUPLOAD_BATCH_SIZE: usize = 256;
/// Description of pull requests opened without one, like `huggingface_hub`'s.
const DEFAULT_PULL_REQUEST_DESCRIPTION: &str =
    "Pull Request opened with the [hf-hub Rust library](https://docs.rs/hf-hub)";
/// Folders no upload may write into, like `huggingface_hub`'s `FORBIDDEN_FOLDERS`.
const FORBIDDEN_FOLDERS: [&str; 2] = [".git", ".cache"];
/// Commit retries back off like `huggingface_hub`'s `http_backoff`: the pre-jitter wait starts at 1s,
/// doubles up to an 8s cap, and jitter scales each wait by a random factor in `[0, 1)`. A replayed
/// commit whose first attempt landed after all makes an empty duplicate commit; if it carries
/// `parent_commit`, the Hub rejects it with 412 and the upload fails although its first commit
/// landed. `huggingface_hub` behaves the same in both cases.
const COMMIT_RETRY_BASE_DELAY: Duration = Duration::from_millis(500);
const COMMIT_RETRY_MAX_DELAY: Duration = Duration::from_secs(8);
/// Files of a preupload chunk read at once, for its preupload sample or its git blob sha1.
const SOURCE_READ_CONCURRENCY: usize = 8;
/// Files-per-commit ladder; grows after fast full commits, shrinks after slow or failed ones.
const COMMIT_SIZE_SCALE: [usize; 10] = [20, 50, 75, 100, 125, 200, 250, 400, 600, 1000];
const INITIAL_COMMIT_SIZE_INDEX: usize = 6;
/// Commits faster than this grow the next batch; slower ones shrink it.
const TARGET_COMMIT_DURATION: Duration = Duration::from_secs(40);
/// A batch older than this is flushed even if under the file cap.
const MAX_COMMIT_INTERVAL: Duration = Duration::from_secs(5 * 60);
/// Budget of base64-inlined (regular) content per commit.
const REGULAR_CONTENT_BYTES_BUDGET: u64 = 100 * 1024 * 1024;

struct AdaptiveCommitSize {
    index: AtomicUsize,
}

impl AdaptiveCommitSize {
    fn new(initial_index: usize) -> Self {
        Self {
            index: AtomicUsize::new(initial_index.min(COMMIT_SIZE_SCALE.len() - 1)),
        }
    }

    fn current(&self) -> usize {
        COMMIT_SIZE_SCALE[self.index.load(Ordering::Relaxed)]
    }

    /// Only a fast commit that filled the current target grows it, so small tail batches do not
    /// inflate the target.
    fn record_success(&self, duration: Duration, files: usize) {
        let index = self.index.load(Ordering::Relaxed);
        let next = if duration < TARGET_COMMIT_DURATION && files >= COMMIT_SIZE_SCALE[index] {
            (index + 1).min(COMMIT_SIZE_SCALE.len() - 1)
        } else if duration > TARGET_COMMIT_DURATION {
            index.saturating_sub(1)
        } else {
            index
        };
        self.index.store(next, Ordering::Relaxed);
    }

    fn record_failure(&self) {
        let index = self.index.load(Ordering::Relaxed);
        self.index.store(index.saturating_sub(1), Ordering::Relaxed);
    }
}

struct PreparedAdd {
    path_in_repo: String,
    source: AddSource,
    size: u64,
    /// Remote sha256 (or Xet hash in Xet mode) of a large file being replaced, compared once xet reports
    /// the local one.
    remote_oid: Option<String>,
    lfs: bool,
    /// Uploaded without sha256 and committed by Xet hash (Xet V2 repos).
    xet_mode: bool,
}

struct BatchAccumulator {
    adds: Vec<PreparedAdd>,
    regular_bytes: u64,
    started_at: Instant,
}

impl BatchAccumulator {
    fn new() -> Self {
        Self {
            adds: Vec::new(),
            regular_bytes: 0,
            started_at: Instant::now(),
        }
    }

    fn push(&mut self, add: PreparedAdd) {
        if self.adds.is_empty() {
            self.started_at = Instant::now();
        }
        if !add.lfs {
            self.regular_bytes += add.size;
        }
        self.adds.push(add);
    }

    fn should_flush(&self, max_files: usize) -> bool {
        !self.adds.is_empty() && (self.adds.len() >= max_files || self.regular_bytes >= REGULAR_CONTENT_BYTES_BUDGET)
    }

    fn take(&mut self) -> Self {
        std::mem::replace(self, Self::new())
    }
}

/// Adds `add` to `batch` and hands back the batch when its size limits are reached. Anything pushed
/// afterwards starts a fresh batch.
fn push_and_take_ready(batch: &mut BatchAccumulator, add: PreparedAdd, max_files: usize) -> Option<BatchAccumulator> {
    batch.push(add);
    batch.should_flush(max_files).then(|| batch.take())
}

/// Next stream item, or `None` if `deadline` passes first.
async fn next_before<S: futures::Stream + Unpin>(stream: &mut S, deadline: Option<Instant>) -> Option<Option<S::Item>> {
    let Some(deadline) = deadline else {
        return Some(stream.next().await);
    };
    let timer = std::pin::pin!(tokio::time::sleep(deadline.saturating_duration_since(Instant::now())));
    match futures::future::select(stream.next(), timer).await {
        futures::future::Either::Left((item, _)) => Some(item),
        futures::future::Either::Right(_) => None,
    }
}

fn duplicate_paths<'a>(paths: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    let mut duplicates = Vec::new();
    for path in paths {
        if !seen.insert(path) && !duplicates.contains(&path) {
            duplicates.push(path);
        }
    }
    duplicates
}

/// Tracks the target ref and commit count across the sequential commits.
struct CommitState {
    revision: String,
    parent_commit: Option<String>,
    pr_num: Option<u64>,
    committed: usize,
}

impl CommitState {
    fn new(revision: String, parent_commit: Option<String>) -> Self {
        Self {
            revision,
            parent_commit,
            pr_num: None,
            committed: 0,
        }
    }

    fn record_pr(&mut self, pr_num: u64) {
        self.revision = format!("refs/pr/{pr_num}");
        self.pr_num = Some(pr_num);
    }

    /// The expected parent only guards the first commit; later ones build on the upload's own commits.
    fn parent_for_next_commit(&self) -> Option<&str> {
        if self.committed == 0 {
            self.parent_commit.as_deref()
        } else {
            None
        }
    }

    fn message_for_next_commit(&self, commit_message: &str) -> String {
        if self.committed == 0 {
            commit_message.to_owned()
        } else {
            format!("{commit_message} (part {})", self.committed + 1)
        }
    }
}

#[derive(Deserialize)]
struct CreatedDiscussion {
    num: u64,
}

/// Rebases the xet `Progress` events of concurrently uploading batches onto the whole upload's
/// totals. `total_bytes` grows as operations are pulled from the stream. Lifecycle events from the
/// inner per-batch calls are dropped; the pipeline emits those once.
struct AggregatingProgress {
    inner: Progress,
    total_bytes: AtomicU64,
    batches: Mutex<BatchTotals>,
}

#[derive(Default)]
struct BatchTotals {
    completed_base: u64,
    transfer_base: u64,
    next_id: u64,
    active: HashMap<u64, BatchSnapshot>,
}

#[derive(Default, Clone, Copy)]
struct BatchSnapshot {
    bytes_completed: u64,
    bytes_per_sec: Option<f64>,
    transfer_bytes_completed: u64,
    transfer_bytes: u64,
    transfer_bytes_per_sec: Option<f64>,
}

impl AggregatingProgress {
    fn new(inner: Progress) -> Self {
        Self {
            inner,
            total_bytes: AtomicU64::new(0),
            batches: Mutex::default(),
        }
    }

    fn add_discovered_bytes(&self, bytes: u64) {
        self.total_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Registers an uploading batch and returns its id and the handler for its xet progress.
    fn start_batch(self: &Arc<Self>) -> (u64, Arc<BatchProgress>) {
        let mut batches = self.batches.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = batches.next_id;
        batches.next_id += 1;
        batches.active.insert(id, BatchSnapshot::default());
        (
            id,
            Arc::new(BatchProgress {
                aggregator: self.clone(),
                id,
            }),
        )
    }

    /// Folds a batch's `content_bytes` (and, for an uploading batch, its transferred bytes) into the base,
    /// and reports the new totals: the batch's regular files never show up in xet's progress.
    fn finish_batch(&self, id: Option<u64>, content_bytes: u64) {
        let mut batches = self.batches.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(snapshot) = id.and_then(|id| batches.active.remove(&id)) {
            batches.transfer_base += snapshot.transfer_bytes_completed;
        }
        batches.completed_base += content_bytes;
        self.emit_totals(&batches, Vec::new());
    }

    fn record(&self, id: u64, snapshot: BatchSnapshot, files: &[crate::progress::FileProgress]) {
        let mut batches = self.batches.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot) = batches.active.get_mut(&id) else {
            return;
        };
        // xet's counters only grow, so a smaller one comes from a poll that raced the final report.
        if snapshot.bytes_completed < slot.bytes_completed
            || snapshot.transfer_bytes_completed < slot.transfer_bytes_completed
        {
            return;
        }
        *slot = snapshot;
        self.emit_totals(&batches, files.to_vec());
    }

    /// Reports the current totals. Called with the batch lock held, so concurrent batches' totals
    /// reach the handler in the order they were computed and never go backwards.
    fn emit_totals(&self, batches: &BatchTotals, files: Vec<crate::progress::FileProgress>) {
        self.inner
            .on_progress(&ProgressEvent::Upload(self.totals_event(batches, files)));
    }

    fn totals_event(&self, batches: &BatchTotals, files: Vec<crate::progress::FileProgress>) -> UploadEvent {
        let mut totals = BatchSnapshot {
            bytes_completed: batches.completed_base,
            transfer_bytes_completed: batches.transfer_base,
            transfer_bytes: batches.transfer_base,
            ..BatchSnapshot::default()
        };
        for active in batches.active.values() {
            totals.bytes_completed += active.bytes_completed;
            totals.transfer_bytes_completed += active.transfer_bytes_completed;
            totals.transfer_bytes += active.transfer_bytes;
            totals.bytes_per_sec = sum_rates(totals.bytes_per_sec, active.bytes_per_sec);
            totals.transfer_bytes_per_sec = sum_rates(totals.transfer_bytes_per_sec, active.transfer_bytes_per_sec);
        }
        UploadEvent::Progress {
            bytes_completed: totals.bytes_completed,
            total_bytes: self.total_bytes.load(Ordering::Relaxed),
            bytes_per_sec: totals.bytes_per_sec,
            transfer_bytes_completed: totals.transfer_bytes_completed,
            transfer_bytes: totals.transfer_bytes,
            transfer_bytes_per_sec: totals.transfer_bytes_per_sec,
            files,
        }
    }
}

fn sum_rates(total: Option<f64>, rate: Option<f64>) -> Option<f64> {
    match (total, rate) {
        (Some(total), Some(rate)) => Some(total + rate),
        (total, rate) => total.or(rate),
    }
}

/// Progress handler for one batch's xet upload, forwarding into the upload-wide aggregate.
struct BatchProgress {
    aggregator: Arc<AggregatingProgress>,
    id: u64,
}

impl ProgressHandler for BatchProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        match event {
            ProgressEvent::Upload(UploadEvent::Progress {
                bytes_completed,
                bytes_per_sec,
                transfer_bytes_completed,
                transfer_bytes,
                transfer_bytes_per_sec,
                files,
                ..
            }) => self.aggregator.record(
                self.id,
                BatchSnapshot {
                    bytes_completed: *bytes_completed,
                    bytes_per_sec: *bytes_per_sec,
                    transfer_bytes_completed: *transfer_bytes_completed,
                    transfer_bytes: *transfer_bytes,
                    transfer_bytes_per_sec: *transfer_bytes_per_sec,
                },
                files,
            ),
            ProgressEvent::Upload(_) => {},
            ProgressEvent::Download(_) => self.aggregator.inner.on_progress(event),
        }
    }
}

/// Why a classified file is left out of the upload.
enum Skipped {
    Unchanged,
    Ignored,
}

/// An LFS file of a batch whose xet upload is in flight.
struct PendingLfs {
    path_in_repo: String,
    size: u64,
    remote_oid: Option<String>,
    xet_mode: bool,
}

struct LfsBatch {
    files: Vec<PendingLfs>,
    /// Running from the moment the batch is sealed; aborted when dropped, so a failed upload stops the
    /// batches still uploading behind it.
    upload: AbortOnDropHandle<HFResult<Vec<XetFileInfo>>>,
    progress_id: Option<u64>,
}

/// A sealed batch handed to the committer, whose LFS files may still be uploading.
#[derive(Default)]
struct CommitJob {
    regular_adds: Vec<CommitOperation>,
    lfs: Option<LfsBatch>,
    content_bytes: u64,
    /// Remote deletes; only the final job carries any.
    deletes: Vec<CommitOperation>,
    is_last: bool,
}

impl CommitJob {
    /// Marks this as the upload's final job, carrying every delete not superseded by an upload.
    fn finish(&mut self, pending_deletes: &mut BTreeSet<String>) {
        self.is_last = true;
        self.deletes = std::mem::take(pending_deletes)
            .into_iter()
            .map(CommitOperation::delete)
            .collect();
    }
}

/// Uploaded LFS files ready to commit, minus those whose content already matches the remote.
struct ResolvedLfs {
    adds: Vec<CommitOperation>,
    uploaded: HashMap<String, (LargeFileOid, u64)>,
    unchanged: usize,
}

/// Pairs a batch's LFS files with xet's per-file results (in the same order), using the sha256 xet
/// computed while chunking (or the Xet hash, in Xet mode) for both the `lfsFile` oid and the unchanged
/// check, like `huggingface_hub`.
fn resolve_lfs_uploads(files: Vec<PendingLfs>, infos: Vec<XetFileInfo>) -> HFResult<ResolvedLfs> {
    if files.len() != infos.len() {
        return Err(HFError::Other(format!("xet returned {} upload results for {} files", infos.len(), files.len())));
    }
    let mut resolved = ResolvedLfs {
        adds: Vec::with_capacity(files.len()),
        uploaded: HashMap::with_capacity(files.len()),
        unchanged: 0,
    };
    for (file, info) in files.into_iter().zip(infos) {
        let oid = if file.xet_mode {
            LargeFileOid::Xet(info.hash)
        } else {
            LargeFileOid::Sha256(
                info.sha256
                    .ok_or_else(|| HFError::Other(format!("xet upload of {} returned no sha256", file.path_in_repo)))?,
            )
        };
        if file.remote_oid.as_deref() == Some(oid.as_str()) {
            tracing::debug!(path = file.path_in_repo.as_str(), "skipping unchanged file");
            resolved.unchanged += 1;
            continue;
        }
        resolved.uploaded.insert(file.path_in_repo.clone(), (oid, file.size));
        resolved.adds.push(uploaded_lfs_operation(file.path_in_repo));
    }
    Ok(resolved)
}

/// Settings shared by every batch of one upload.
struct PipelineContext<'a> {
    revision: &'a str,
    progress: &'a Option<Progress>,
    create_pr: bool,
    commit_size: &'a AdaptiveCommitSize,
    aggregator: Option<Arc<AggregatingProgress>>,
    opened_pr: OnceLock<u64>,
    max_commit_interval: Duration,
    committing_emitted: AtomicBool,
    /// Cancelled when the coordinator fails: the committer finishes any commit already sent, then stops.
    stop_committer: CancellationToken,
}

impl<T: RepoType> HFRepository<T> {
    pub(super) async fn upload_operations_pipeline(
        &self,
        operations: UploadOperationStream,
        params: UploadOperationsParams,
    ) -> HFResult<CommitInfo> {
        self.upload_operations_pipeline_tuned(operations, params, MAX_COMMIT_INTERVAL, INITIAL_COMMIT_SIZE_INDEX)
            .await
    }

    async fn upload_operations_pipeline_tuned(
        &self,
        operations: UploadOperationStream,
        params: UploadOperationsParams,
        max_commit_interval: Duration,
        initial_commit_size_index: usize,
    ) -> HFResult<CommitInfo> {
        if params.create_pr
            && let Some(revision) = params.revision.as_deref()
            && revision != constants::DEFAULT_REVISION
        {
            return Err(HFError::InvalidParameter(format!(
                "cannot use create_pr=true with revision={revision:?}: pull requests created by upload_folder are always opened against the default branch; don't set revision when create_pr=true"
            )));
        }
        let delete_patterns = params
            .delete_patterns
            .as_deref()
            .map(|patterns| compile_patterns(patterns.iter().map(String::as_str)))
            .transpose()?;
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let commit_message = params.commit_message.as_deref().unwrap_or("Upload files");

        let pending_deletes = match &delete_patterns {
            Some(patterns) => self.list_delete_candidates(revision, &params.delete_root, patterns).await?,
            None => BTreeSet::new(),
        };

        params.progress.emit(UploadEvent::Start {
            total_files: 0,
            total_bytes: 0,
        });

        let commit_size = AdaptiveCommitSize::new(initial_commit_size_index);
        let context = PipelineContext {
            revision,
            progress: &params.progress,
            create_pr: params.create_pr,
            commit_size: &commit_size,
            aggregator: params.progress.clone().map(|inner| Arc::new(AggregatingProgress::new(inner))),
            opened_pr: OnceLock::new(),
            max_commit_interval,
            committing_emitted: AtomicBool::new(false),
            stop_committer: CancellationToken::new(),
        };

        // While the committer finishes one batch, one more queued batch and the one being sent keep uploading
        // (like `huggingface_hub`'s single-slot queue plus its coordinator's open batch); the coordinator then
        // waits, which bounds both concurrent uploads and memory.
        let (job_sender, job_receiver) = mpsc::channel::<CommitJob>(1);
        let coordinator =
            std::pin::pin!(self.coordinate(operations, &context, pending_deletes, params.gitignore, job_sender));
        let committer = std::pin::pin!(self.commit_batches(
            job_receiver,
            &context,
            CommitState::new(revision.to_string(), params.parent_commit),
            commit_message,
            params.commit_description.as_deref(),
            &params.progress,
        ));
        // A failing committer drops the coordinator right away. A failing coordinator stops the committer
        // without cutting off a commit request already sent, so its outcome is known: queued batches are
        // dropped and their xet uploads aborted.
        let result = match futures::future::select(coordinator, committer).await {
            futures::future::Either::Left((Ok(()), committer)) => committer.await,
            futures::future::Either::Left((Err(err), committer)) => {
                context.stop_committer.cancel();
                let _ = committer.await;
                Err(err)
            },
            // The committer can only finish first by failing: otherwise it waits for the coordinator's job sender.
            futures::future::Either::Right((result, _)) => result,
        };
        let info = match result {
            Ok(info) => info,
            Err(err) => {
                if let Some(&pr_num) = context.opened_pr.get() {
                    tracing::warn!(
                        pr_num,
                        pr_url = %self.pr_url(pr_num),
                        resume_revision = %format!("refs/pr/{pr_num}"),
                        error = %err,
                        "upload to pull request did not complete; to resume into the same pull request, re-run with \
                         revision=\"refs/pr/N\" and without create_pr (create_pr=true would open a new pull request)"
                    );
                }
                return Err(err);
            },
        };

        if !context.committing_emitted.load(Ordering::Relaxed) {
            params.progress.emit(UploadEvent::Committing);
        }
        params.progress.emit(UploadEvent::Complete);
        Ok(info)
    }

    /// Remote files under `delete_root` whose path relative to it matches `patterns`, like
    /// `huggingface_hub`'s `_prepare_folder_deletions`. The root `.gitattributes` is always kept.
    async fn list_delete_candidates(
        &self,
        revision: &str,
        delete_root: &str,
        patterns: &GlobSet,
    ) -> HFResult<BTreeSet<String>> {
        let stream = self.list_tree().revision(revision.to_string()).recursive(true).send()?;
        futures::pin_mut!(stream);
        let mut candidates = BTreeSet::new();
        while let Some(entry) = stream.next().await {
            if let RepoTreeEntry::File { path, .. } = entry?
                && path != ".gitattributes"
                && path
                    .strip_prefix(delete_root)
                    .is_some_and(|relative| patterns.is_match(relative))
            {
                candidates.insert(path);
            }
        }
        Ok(candidates)
    }

    async fn coordinate(
        &self,
        mut operations: UploadOperationStream,
        context: &PipelineContext<'_>,
        mut pending_deletes: BTreeSet<String>,
        mut gitignore: Option<String>,
        mut job_sender: mpsc::Sender<CommitJob>,
    ) -> HFResult<()> {
        let mut batch = BatchAccumulator::new();
        let mut chunk = Vec::with_capacity(PREUPLOAD_BATCH_SIZE);
        let mut chunk_started_at = None;
        loop {
            let mut deadline_passed = false;
            let mut stream_done = false;
            let mut target_reached = false;
            while chunk.len() < PREUPLOAD_BATCH_SIZE {
                if batch.adds.len() + chunk.len() >= context.commit_size.current() {
                    target_reached = true;
                    break;
                }
                let oldest_pending = match (batch.adds.is_empty(), chunk_started_at) {
                    (false, Some(chunk_started)) => Some(batch.started_at.min(chunk_started)),
                    (false, None) => Some(batch.started_at),
                    (true, chunk_started) => chunk_started,
                };
                let deadline = oldest_pending.map(|started| started + context.max_commit_interval);
                match next_before(&mut operations, deadline).await {
                    Some(Some(operation)) => {
                        chunk.push(accept_operation(operation, &mut pending_deletes)?);
                        chunk_started_at.get_or_insert_with(Instant::now);
                    },
                    Some(None) => {
                        stream_done = true;
                        break;
                    },
                    None => {
                        deadline_passed = true;
                        break;
                    },
                }
            }
            // Learning about EOF now lets the batch about to flush be marked as the last one.
            if target_reached && chunk.len() < PREUPLOAD_BATCH_SIZE {
                match operations.next().now_or_never() {
                    Some(Some(operation)) => chunk.push(accept_operation(operation, &mut pending_deletes)?),
                    Some(None) => stream_done = true,
                    None => {},
                }
            }
            let prepared = self.classify_chunk(&mut chunk, &mut gitignore, context).await?;
            chunk_started_at = None;
            let prepared_count = prepared.len();
            for (index, add) in prepared.into_iter().enumerate() {
                if let Some(ready) = push_and_take_ready(&mut batch, add, context.commit_size.current()) {
                    let mut job = self.start_batch(ready, context);
                    if stream_done && index + 1 == prepared_count {
                        job.finish(&mut pending_deletes);
                    }
                    send_job(&mut job_sender, job).await?;
                }
            }
            if stream_done {
                let mut job = if !batch.adds.is_empty() {
                    self.start_batch(batch, context)
                } else if !pending_deletes.is_empty() {
                    CommitJob::default()
                } else {
                    return Ok(());
                };
                job.finish(&mut pending_deletes);
                return send_job(&mut job_sender, job).await;
            }
            let batch_expired = batch.started_at.elapsed() >= context.max_commit_interval;
            if !batch.adds.is_empty()
                && (deadline_passed || batch_expired || batch.should_flush(context.commit_size.current()))
            {
                let job = self.start_batch(batch.take(), context);
                send_job(&mut job_sender, job).await?;
            }
        }
    }

    /// Classify (and drain) a chunk of operations via `preupload`, dropping files the Hub ignores or
    /// already holds with identical content. A root `.gitignore` in the chunk replaces `gitignore`,
    /// which is forwarded with this and every later preupload.
    async fn classify_chunk(
        &self,
        chunk: &mut Vec<UploadOperation>,
        gitignore: &mut Option<String>,
        context: &PipelineContext<'_>,
    ) -> HFResult<Vec<PreparedAdd>> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(content) = uploaded_gitignore(chunk.iter().map(|op| (op.path_in_repo.as_str(), &op.source))).await?
        {
            *gitignore = Some(content);
        }
        let prepared: Vec<(UploadOperation, u64, Vec<u8>)> = futures::stream::iter(chunk.drain(..))
            .map(|operation| async move {
                let (size, sample) = prepare_sample(&operation.source).await?;
                Ok::<_, HFError>((operation, size, sample))
            })
            .buffered(SOURCE_READ_CONCURRENCY)
            .try_collect()
            .await?;
        let files: Vec<(&str, u64, &[u8])> = prepared
            .iter()
            .map(|(operation, size, sample)| (operation.path_in_repo.as_str(), *size, sample.as_slice()))
            .collect();
        let preupload_files = self
            .fetch_upload_modes(
                &self.repo_path(),
                self.repo_type.plural(),
                context.revision,
                &files,
                gitignore.as_deref(),
                context.create_pr,
            )
            .await?;
        let preupload_by_path: HashMap<&str, &PreuploadFileInfo> =
            preupload_files.iter().map(|file| (file.path.as_str(), file)).collect();

        let classified: Vec<Result<PreparedAdd, Skipped>> = futures::stream::iter(prepared)
            .map(|(operation, size, _)| {
                let info = preupload_by_path.get(operation.path_in_repo.as_str()).copied();
                async move {
                    let info = info.ok_or_else(|| {
                        HFError::malformed_response(format!(
                            "preupload response has no entry for {}",
                            operation.path_in_repo
                        ))
                    })?;
                    if info.should_ignore {
                        tracing::debug!(path = operation.path_in_repo.as_str(), "skipping file ignored by the Hub");
                        return Ok(Err(Skipped::Ignored));
                    }
                    let lfs = size > 0 && matches!(info.upload_mode, UploadMode::Lfs | UploadMode::Xet);
                    if !lfs
                        && let Some(remote_oid) = info.oid.as_deref()
                        && remote_oid == git_blob_sha1(&operation.source, size).await?
                    {
                        tracing::debug!(path = operation.path_in_repo.as_str(), "skipping unchanged file");
                        return Ok(Err(Skipped::Unchanged));
                    }
                    Ok::<_, HFError>(Ok(PreparedAdd {
                        path_in_repo: operation.path_in_repo,
                        source: operation.source,
                        size,
                        remote_oid: info.remote_large_file_oid().filter(|_| lfs).map(str::to_owned),
                        lfs,
                        xet_mode: info.upload_mode == UploadMode::Xet,
                    }))
                }
            })
            .buffered(SOURCE_READ_CONCURRENCY)
            .try_collect()
            .await?;
        let mut kept = Vec::with_capacity(classified.len());
        let (mut unchanged, mut ignored) = (0, 0);
        for outcome in classified {
            match outcome {
                Ok(add) => kept.push(add),
                Err(Skipped::Unchanged) => unchanged += 1,
                Err(Skipped::Ignored) => ignored += 1,
            }
        }
        report_skipped(context.progress, unchanged, ignored);
        if let Some(aggregator) = &context.aggregator {
            aggregator.add_discovered_bytes(kept.iter().map(|add| add.size).sum());
        }
        Ok(kept)
    }

    /// Seals a batch into a commit job, starting its LFS files' xet upload in the background so the
    /// next batch is classified (and uploaded) while this one finishes.
    fn start_batch(&self, batch: BatchAccumulator, context: &PipelineContext<'_>) -> CommitJob {
        let duplicates = duplicate_paths(batch.adds.iter().map(|add| add.path_in_repo.as_str()));
        if !duplicates.is_empty() {
            tracing::warn!(
                ?duplicates,
                "about to commit several add operations for the same path_in_repo; only the last one is kept"
            );
        }

        let mut job = CommitJob::default();
        let mut lfs_files = Vec::new();
        let mut xet_files: Vec<(String, AddSource)> = Vec::new();
        for add in batch.adds {
            job.content_bytes += add.size;
            if add.lfs {
                lfs_files.push(PendingLfs {
                    path_in_repo: add.path_in_repo.clone(),
                    size: add.size,
                    remote_oid: add.remote_oid,
                    xet_mode: add.xet_mode,
                });
                xet_files.push((add.path_in_repo, add.source));
            } else {
                job.regular_adds.push(CommitOperation::Add {
                    path_in_repo: add.path_in_repo,
                    source: add.source,
                });
            }
        }
        if xet_files.is_empty() {
            return job;
        }

        let (progress_id, batch_progress) = match &context.aggregator {
            Some(aggregator) => {
                let (id, handler) = aggregator.start_batch();
                (Some(id), Some(Progress::from(handler as Arc<dyn ProgressHandler>)))
            },
            None => (None, None),
        };
        // A repo's large files share one mode; sha256 is only skipped when no file of the batch needs it.
        let sha256_policy = if lfs_files.iter().all(|file| file.xet_mode) {
            Sha256Policy::Skip
        } else {
            Sha256Policy::Compute
        };
        let repository = self.clone();
        let revision = context.revision.to_string();
        let create_pr = context.create_pr;
        let upload = tokio::spawn(async move {
            repository
                .xet_upload(&xet_files, &revision, create_pr, sha256_policy, &batch_progress)
                .await
        });
        job.lfs = Some(LfsBatch {
            files: lfs_files,
            upload: AbortOnDropHandle::new(upload),
            progress_id,
        });
        job
    }

    async fn commit_batches(
        &self,
        mut job_receiver: mpsc::Receiver<CommitJob>,
        context: &PipelineContext<'_>,
        mut state: CommitState,
        commit_message: &str,
        commit_description: Option<&str>,
        progress: &Option<Progress>,
    ) -> HFResult<CommitInfo> {
        let stop = &context.stop_committer;
        let mut last_info: Option<CommitInfo> = None;
        let stopped = |state: &CommitState, last_info: &Option<CommitInfo>| {
            tracing::warn!(
                commits_landed = state.committed,
                last_commit_oid = last_info.as_ref().and_then(|info| info.commit_oid.as_deref()),
                "upload failed; stopped committing, queued batches were dropped"
            );
            HFError::Other("upload stopped".to_string())
        };
        while let Some(job) = job_receiver.next().await {
            if stop.is_cancelled() {
                return Err(stopped(&state, &last_info));
            }
            let CommitJob {
                mut regular_adds,
                lfs,
                content_bytes,
                mut deletes,
                is_last,
            } = job;
            let mut lfs_uploaded = HashMap::new();
            let mut progress_id = None;
            if let Some(LfsBatch {
                files,
                upload,
                progress_id: id,
            }) = lfs
            {
                let Some(uploaded) = stop.run_until_cancelled(upload).await else {
                    return Err(stopped(&state, &last_info));
                };
                let resolved = resolve_lfs_uploads(
                    files,
                    uploaded.map_err(|e| HFError::Other(format!("xet upload task failed: {e}")))??,
                )?;
                report_skipped(progress, resolved.unchanged, 0);
                regular_adds.extend(resolved.adds);
                lfs_uploaded = resolved.uploaded;
                progress_id = id;
            }
            if let Some(aggregator) = &context.aggregator {
                aggregator.finish_batch(progress_id, content_bytes);
            }
            // Deletes follow the adds, so they land in the final job's last pieces; a long delete list is
            // spread over several commits of the current size.
            regular_adds.append(&mut deletes);
            let mut pending_pieces = VecDeque::from(split_into_pieces(regular_adds, context.commit_size.current()));
            while let Some(operations) = pending_pieces.pop_front() {
                let operation_count = operations.len();
                if stop.is_cancelled() {
                    return Err(stopped(&state, &last_info));
                }
                if context.create_pr && state.pr_num.is_none() {
                    // Opened explicitly (and lazily, so an upload with nothing to commit opens none) rather
                    // than via `?create_pr=1`, so a retried commit can never open a second pull request.
                    let pr_num = self.create_pull_request(commit_message, commit_description).await?;
                    let _ = context.opened_pr.set(pr_num);
                    state.record_pr(pr_num);
                    progress.emit(UploadEvent::PullRequestOpened {
                        pr_num,
                        pr_url: self.pr_url(pr_num),
                    });
                }
                if is_last && !context.committing_emitted.swap(true, Ordering::Relaxed) {
                    progress.emit(UploadEvent::Committing);
                }

                let started_at = Instant::now();
                let result = self
                    .create_commit_impl(CreateCommitParams {
                        operations: &operations,
                        commit_message: state.message_for_next_commit(commit_message),
                        commit_description: commit_description.map(str::to_owned),
                        revision: Some(state.revision.clone()),
                        create_pr: false,
                        parent_commit: state.parent_for_next_commit().map(str::to_owned),
                        progress: None,
                        pre_uploaded_lfs: Some(&lfs_uploaded),
                        retry_config: Some(commit_retry_config(self.hf_client.retry_config())),
                    })
                    .await;
                let info = match result {
                    Ok(info) => info,
                    Err(err) => {
                        if operation_count <= COMMIT_SIZE_SCALE[0] || is_non_retryable_commit_error(&err) {
                            return Err(err);
                        }
                        context.commit_size.record_failure();
                        tracing::warn!(
                            operations = operation_count,
                            retry_commit_size = context.commit_size.current(),
                            error = %err,
                            "commit failed; retrying in smaller chunks"
                        );
                        for piece in split_into_pieces(operations, context.commit_size.current()).into_iter().rev() {
                            pending_pieces.push_front(piece);
                        }
                        continue;
                    },
                };
                context.commit_size.record_success(started_at.elapsed(), operation_count);
                state.committed += 1;
                tracing::info!(
                    commit_index = state.committed - 1,
                    commit_oid = info.commit_oid.as_deref(),
                    files = operations.len(),
                    "upload batch committed"
                );
                progress.emit(UploadEvent::CommitCompleted {
                    commit_index: state.committed - 1,
                    commit_oid: info.commit_oid.clone(),
                });
                last_info = Some(info);
            }
        }

        let Some(mut info) = last_info else {
            return self.head_commit_info(&state.revision, commit_message).await;
        };
        if let Some(pr_num) = state.pr_num {
            info.pr_num = Some(pr_num);
            info.pr_url = Some(self.pr_url(pr_num));
        }
        Ok(info)
    }

    /// Nothing was committed: mirror `create_commit` and describe the revision's current head.
    async fn head_commit_info(&self, revision: &str, commit_message: &str) -> HFResult<CommitInfo> {
        tracing::warn!("no files changed; skipping to prevent an empty commit");
        let stream = self.list_commits().revision(revision.to_string()).limit(1).send()?;
        futures::pin_mut!(stream);
        let head = stream.next().await.transpose()?.map(|commit| commit.id);
        Ok(CommitInfo {
            commit_url: head.as_ref().map(|sha| {
                format!(
                    "{}/{}{}/commit/{sha}",
                    self.hf_client.endpoint(),
                    self.repo_type.url_prefix(),
                    self.repo_path()
                )
            }),
            commit_message: Some(commit_message.to_string()),
            commit_description: None,
            commit_oid: head,
            pr_url: None,
            pr_num: None,
        })
    }

    async fn create_pull_request(&self, title: &str, description: Option<&str>) -> HFResult<u64> {
        let url = format!("{}/discussions", self.hf_client.api_url(self.repo_type.plural(), &self.repo_path()));
        let body = serde_json::json!({
            "title": title.trim(),
            "description": description.map(str::trim).filter(|description| !description.is_empty()).unwrap_or(DEFAULT_PULL_REQUEST_DESCRIPTION),
            "pullRequest": true,
        });
        let response = self
            .hf_client
            .http_client()
            .post(&url)
            .headers(self.hf_client.auth_headers())
            .json(&body)
            .send()
            .await?;
        let repo_path = self.repo_path();
        let response = self
            .hf_client
            .check_response(response, Some(&repo_path), NotFoundContext::Repo)
            .await?;
        let created: CreatedDiscussion = response.json().await?;
        tracing::info!(pr_num = created.num, "opened pull request for upload");
        Ok(created.num)
    }

    fn pr_url(&self, pr_num: u64) -> String {
        format!(
            "{}/{}{}/discussions/{pr_num}",
            self.hf_client.endpoint(),
            self.repo_type.url_prefix(),
            self.repo_path()
        )
    }
}

/// Commit operation for a file whose content xet already holds. `create_commit_impl` writes an
/// `lfsFile` entry from `lfs_uploaded` for it and never reads the source, so the content is
/// released here instead of being kept alive until the commit lands.
fn uploaded_lfs_operation(path_in_repo: String) -> CommitOperation {
    CommitOperation::Add {
        path_in_repo,
        source: AddSource::Bytes(bytes::Bytes::new()),
    }
}

fn report_skipped(progress: &Option<Progress>, unchanged: usize, ignored: usize) {
    if unchanged + ignored > 0 {
        progress.emit(UploadEvent::FilesSkipped { unchanged, ignored });
    }
}

fn commit_retry_config(client_config: &RetryConfig) -> RetryConfig {
    RetryConfig {
        max_attempts: client_config.max_attempts,
        base_delay: client_config.base_delay.max(COMMIT_RETRY_BASE_DELAY),
        max_delay: Some(COMMIT_RETRY_MAX_DELAY),
    }
}

fn split_into_pieces(mut operations: Vec<CommitOperation>, piece_size: usize) -> Vec<Vec<CommitOperation>> {
    let mut pieces = Vec::with_capacity(operations.len().div_ceil(piece_size));
    while !operations.is_empty() {
        let rest = operations.split_off(piece_size.min(operations.len()));
        pieces.push(std::mem::replace(&mut operations, rest));
    }
    pieces
}

/// Commit failures that a smaller commit cannot fix: malformed or unprocessable commits, rejected
/// credentials or permissions, a missing repository or revision, and conflicting or
/// failed-precondition (e.g., `parent_commit`) commits.
fn is_non_retryable_commit_error(err: &HFError) -> bool {
    match err {
        HFError::AuthRequired { .. }
        | HFError::Forbidden { .. }
        | HFError::RepoNotFound { .. }
        | HFError::RevisionNotFound { .. }
        | HFError::EntryNotFound { .. }
        | HFError::Conflict { .. } => true,
        HFError::Http { context } => matches!(context.status.as_u16(), 400 | 401 | 403 | 404 | 409 | 412 | 422),
        _ => false,
    }
}

/// Validates an operation pulled from the stream and drops its path from the pending deletes: a
/// path uploaded by this call is never deleted.
fn accept_operation(
    operation: HFResult<UploadOperation>,
    pending_deletes: &mut BTreeSet<String>,
) -> HFResult<UploadOperation> {
    let mut operation = operation?;
    normalize_path_in_repo(&mut operation.path_in_repo)?;
    pending_deletes.remove(&operation.path_in_repo);
    Ok(operation)
}

/// Mirrors `huggingface_hub`'s `_validate_path_in_repo`: drops a leading `/` or `./`, and rejects
/// paths with `.` or `..` segments or inside a `.git` or `.cache` folder.
fn normalize_path_in_repo(path_in_repo: &mut String) -> HFResult<()> {
    let without_slash = path_in_repo.strip_prefix('/').unwrap_or(path_in_repo);
    let normalized = without_slash.strip_prefix("./").unwrap_or(without_slash);
    if normalized.is_empty() || normalized.split('/').any(|segment| segment == "." || segment == "..") {
        return Err(HFError::InvalidParameter(format!(
            "invalid path_in_repo {path_in_repo:?}: it must name a file and cannot contain `.` or `..` segments"
        )));
    }
    if let Some(forbidden) = normalized.split('/').find(|segment| FORBIDDEN_FOLDERS.contains(segment)) {
        return Err(HFError::InvalidParameter(format!(
            "invalid path_in_repo {path_in_repo:?}: cannot upload files inside a `{forbidden}` folder"
        )));
    }
    let stripped = path_in_repo.len() - normalized.len();
    path_in_repo.drain(..stripped);
    Ok(())
}

async fn send_job(job_sender: &mut mpsc::Sender<CommitJob>, job: CommitJob) -> HFResult<()> {
    job_sender
        .send(job)
        .await
        .map_err(|_| HFError::Other("upload committer stopped before all batches were sent".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uploaded_lfs_operation_holds_no_content() {
        let CommitOperation::Add { path_in_repo, source } = uploaded_lfs_operation("big.bin".to_string()) else {
            panic!("expected an add operation");
        };
        assert_eq!(path_in_repo, "big.bin");
        assert!(matches!(source, AddSource::Bytes(bytes) if bytes.is_empty()));
    }

    #[test]
    fn commit_size_grows_after_fast_full_commit_and_shrinks_after_slow_commit() {
        let size = AdaptiveCommitSize::new(INITIAL_COMMIT_SIZE_INDEX);
        size.record_success(Duration::from_secs(5), 250);
        assert_eq!(size.current(), 400);
        size.record_success(Duration::from_secs(120), 400);
        size.record_success(Duration::from_secs(120), 250);
        assert_eq!(size.current(), 200);
    }

    #[test]
    fn commit_size_does_not_grow_after_fast_partial_commit() {
        let size = AdaptiveCommitSize::new(INITIAL_COMMIT_SIZE_INDEX);
        size.record_success(Duration::from_secs(5), 249);
        assert_eq!(size.current(), 250);
    }

    #[test]
    fn commit_size_shrinks_on_failure() {
        let size = AdaptiveCommitSize::new(INITIAL_COMMIT_SIZE_INDEX);
        size.record_failure();
        assert_eq!(size.current(), 200);
    }

    #[test]
    fn commit_size_is_clamped_to_scale() {
        let size = AdaptiveCommitSize::new(INITIAL_COMMIT_SIZE_INDEX);
        for _ in 0..20 {
            size.record_success(Duration::from_secs(1), 1000);
        }
        assert_eq!(size.current(), 1000);
        for _ in 0..20 {
            size.record_failure();
        }
        assert_eq!(size.current(), 20);
    }

    fn prepared_at(path: &str, size: u64, lfs: bool) -> PreparedAdd {
        PreparedAdd {
            path_in_repo: path.to_string(),
            source: AddSource::bytes(Vec::new()),
            size,
            remote_oid: None,
            lfs,
            xet_mode: false,
        }
    }

    fn prepared(size: u64, lfs: bool) -> PreparedAdd {
        prepared_at("f", size, lfs)
    }

    #[test]
    fn empty_batch_never_flushes() {
        assert!(!BatchAccumulator::new().should_flush(1));
    }

    /// Feeds one preupload chunk through the per-file flush and returns the committed batch sizes.
    fn flush_sizes(adds: Vec<PreparedAdd>, max_files: usize) -> (Vec<usize>, usize) {
        let mut batch = BatchAccumulator::new();
        let sizes = adds
            .into_iter()
            .filter_map(|add| push_and_take_ready(&mut batch, add, max_files))
            .map(|flushed| flushed.adds.len())
            .collect();
        (sizes, batch.adds.len())
    }

    #[test]
    fn flushes_mid_chunk_at_small_target_and_carries_leftovers() {
        let adds = (0..PREUPLOAD_BATCH_SIZE).map(|_| prepared(1, false)).collect();
        let (sizes, leftover) = flush_sizes(adds, 20);
        assert_eq!(sizes, vec![20; PREUPLOAD_BATCH_SIZE / 20]);
        assert_eq!(leftover, PREUPLOAD_BATCH_SIZE % 20);
    }

    #[test]
    fn regular_byte_budget_is_checked_per_file() {
        let half = REGULAR_CONTENT_BYTES_BUDGET / 2;
        let adds = vec![
            prepared(half, false),
            prepared(half, false),
            prepared(half, false),
            prepared(REGULAR_CONTENT_BYTES_BUDGET, true),
            prepared(1, false),
        ];
        let (sizes, leftover) = flush_sizes(adds, 1000);
        assert_eq!(sizes, vec![2]);
        assert_eq!(leftover, 3);
    }

    #[test]
    fn duplicate_paths_are_reported_once() {
        assert_eq!(duplicate_paths(["a", "b", "a", "c", "a", "b"]), vec!["a", "b"]);
        assert!(duplicate_paths(["a", "b"]).is_empty());
    }

    #[test]
    fn path_in_repo_is_normalized_and_validated() {
        let normalize = |path: &str| {
            let mut path = path.to_string();
            normalize_path_in_repo(&mut path).map(|()| path)
        };
        assert_eq!(normalize("/a/b.txt").unwrap(), "a/b.txt");
        assert_eq!(normalize("./a.txt").unwrap(), "a.txt");
        assert_eq!(normalize("a/.gitattributes").unwrap(), "a/.gitattributes");
        assert_eq!(normalize("a/.cachex").unwrap(), "a/.cachex");
        for invalid in [
            ".cache/x",
            "a/.cache/b",
            "",
            "/",
            ".",
            "a/../b",
            "../a",
            "a/./b",
            ".git/config",
            "sub/.git/HEAD",
            ".git",
        ] {
            assert!(matches!(normalize(invalid), Err(HFError::InvalidParameter(_))), "{invalid:?}");
        }
    }

    #[test]
    fn commit_retries_wait_like_huggingface_hub() {
        let client_config = RetryConfig {
            max_attempts: 3,
            base_delay: Duration::from_millis(100),
            max_delay: None,
        };
        let config = commit_retry_config(&client_config);
        assert_eq!(config.max_attempts, 3);
        assert_eq!(config.base_delay, Duration::from_millis(500));
        assert_eq!(config.max_delay, Some(Duration::from_secs(8)));
    }

    #[test]
    fn non_retryable_errors_are_classified() {
        let context = |status: u16| {
            let response = http::Response::builder().status(status).body("").unwrap();
            let response = reqwest::Response::from(response);
            futures::executor::block_on(crate::error::HttpErrorContext::from_response(response))
        };
        assert!(is_non_retryable_commit_error(&HFError::Forbidden {
            context: Box::new(context(403))
        }));
        assert!(is_non_retryable_commit_error(&HFError::Http {
            context: Box::new(context(412))
        }));
        for status in [400, 422] {
            assert!(
                is_non_retryable_commit_error(&HFError::Http {
                    context: Box::new(context(status))
                }),
                "{status}"
            );
        }
        for status in [413, 500] {
            assert!(
                !is_non_retryable_commit_error(&HFError::Http {
                    context: Box::new(context(status))
                }),
                "{status}"
            );
        }
        assert!(!is_non_retryable_commit_error(&HFError::Other("timeout".to_string())));
    }

    type Recorded = Arc<Mutex<Vec<String>>>;

    /// Behaviour of the fake Hub started by [`spawn_hub`].
    #[derive(Clone)]
    struct HubConfig {
        /// The first `rejected_commits` commits fail with `reject_status`; later ones succeed.
        rejected_commits: usize,
        reject_status: &'static str,
        /// Files listed by the tree endpoint.
        tree: Vec<&'static str>,
        /// Remote oid reported by `preupload`, per path.
        remote_oids: HashMap<String, String>,
        /// Paths `preupload` reports as ignored.
        ignored: Vec<&'static str>,
        /// Paths `preupload` reports with the `lfs` upload mode.
        lfs_paths: Vec<&'static str>,
        /// Paths left out of the `preupload` response.
        drop_from_preupload: Vec<&'static str>,
        /// The xet write-token endpoint holds each request until this many have arrived (or 5s pass),
        /// then answers 404.
        xet_token_quorum: usize,
        /// Number of xet write-token requests received so far.
        xet_token_requests: Arc<AtomicUsize>,
        /// Largest number of xet write-token requests seen while any was still held.
        xet_token_peak: Arc<AtomicUsize>,
        /// Every pull request creation body received.
        discussion_bodies: Arc<Mutex<Vec<serde_json::Value>>>,
        /// Every `preupload` request body received.
        preupload_bodies: Arc<Mutex<Vec<serde_json::Value>>>,
        /// How long the commit endpoint waits before answering.
        commit_delay: Duration,
        /// Number of commit requests received so far, counted before `commit_delay`.
        commit_requests_received: Arc<AtomicUsize>,
    }

    impl Default for HubConfig {
        fn default() -> Self {
            Self {
                rejected_commits: 0,
                reject_status: "403 Forbidden",
                tree: vec!["old.txt"],
                remote_oids: HashMap::new(),
                ignored: Vec::new(),
                lfs_paths: Vec::new(),
                preupload_bodies: Arc::default(),
                discussion_bodies: Arc::default(),
                xet_token_quorum: 0,
                xet_token_requests: Arc::default(),
                xet_token_peak: Arc::default(),
                drop_from_preupload: Vec::new(),
                commit_delay: Duration::ZERO,
                commit_requests_received: Arc::default(),
            }
        }
    }

    impl HubConfig {
        fn preupload_response(&self, request_body: &[u8]) -> String {
            let request: serde_json::Value = serde_json::from_slice(request_body).unwrap();
            self.preupload_bodies.lock().unwrap().push(request.clone());
            let files: Vec<serde_json::Value> = request["files"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|file| !self.drop_from_preupload.contains(&file["path"].as_str().unwrap()))
                .map(|file| {
                    let path = file["path"].as_str().unwrap();
                    serde_json::json!({
                        "path": path,
                        "uploadMode": if self.lfs_paths.contains(&path) { "lfs" } else { "regular" },
                        "shouldIgnore": self.ignored.contains(&path),
                        "oid": self.remote_oids.get(path),
                    })
                })
                .collect();
            serde_json::json!({ "files": files }).to_string()
        }

        fn tree_response(&self) -> String {
            let entries: Vec<serde_json::Value> = self
                .tree
                .iter()
                .map(|path| serde_json::json!({"type": "file", "oid": "o", "size": 1, "path": path}))
                .collect();
            serde_json::Value::Array(entries).to_string()
        }
    }

    /// Minimal Hub stand-in. Records each request line, with the number of committed files and
    /// deletes appended to successful commit requests, and every commit request body.
    async fn spawn_hub(config: HubConfig) -> (String, Recorded, Recorded) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let commit_bodies = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let recorded_bodies = commit_bodies.clone();
        let remaining_rejections = Arc::new(AtomicUsize::new(config.rejected_commits));
        let config = Arc::new(config);
        tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(serve_connection(
                    sock,
                    config.clone(),
                    remaining_rejections.clone(),
                    recorded.clone(),
                    recorded_bodies.clone(),
                ));
            }
        });
        (format!("http://{addr}"), requests, commit_bodies)
    }

    async fn serve_connection(
        mut sock: tokio::net::TcpStream,
        config: Arc<HubConfig>,
        remaining_rejections: Arc<AtomicUsize>,
        recorded: Recorded,
        recorded_bodies: Recorded,
    ) {
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let header_end = loop {
            let read = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await.unwrap_or(0);
            if read == 0 {
                break None;
            }
            raw.extend_from_slice(&buf[..read]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break Some(pos + 4);
            }
        };
        let Some(header_end) = header_end else {
            return;
        };
        let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
        let content_length: usize = head
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().to_string())
            })
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        while raw.len() < header_end + content_length {
            let read = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await.unwrap_or(0);
            if read == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..read]);
        }
        let request_body = &raw[header_end..];
        let mut request_line = head.lines().next().unwrap_or_default().to_string();
        let is_commit = request_line.contains("/commit/");
        if is_commit {
            config.commit_requests_received.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(config.commit_delay).await;
            recorded_bodies
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(request_body).to_string());
        }
        let rejected = is_commit
            && remaining_rejections
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| remaining.checked_sub(1))
                .is_ok();
        let (status, body) = if rejected {
            (config.reject_status, r#"{"error":"no"}"#.to_string())
        } else if is_commit {
            let commit_body = String::from_utf8_lossy(request_body);
            let files = commit_body.matches(r#""key":"file""#).count();
            let deletes = commit_body.matches(r#""key":"deletedFile""#).count();
            request_line.push_str(&format!(" deletes={deletes} files={files}"));
            ("200 OK", r#"{"commitOid":"abc"}"#.to_string())
        } else if request_line.contains("/tree/") {
            ("200 OK", config.tree_response())
        } else if request_line.contains("/commits/") {
            ("200 OK", r#"[{"id":"head0","authors":[],"title":"t","message":"m"}]"#.to_string())
        } else if request_line.contains("/discussions") {
            if let Ok(body) = serde_json::from_slice(request_body) {
                config.discussion_bodies.lock().unwrap().push(body);
            }
            ("200 OK", r#"{"num":3}"#.to_string())
        } else if request_line.contains("/preupload/") {
            ("200 OK", config.preupload_response(request_body))
        } else if request_line.contains("/xet-write-token/") {
            config.xet_token_requests.fetch_add(1, Ordering::SeqCst);
            let started = Instant::now();
            while config.xet_token_requests.load(Ordering::SeqCst) < config.xet_token_quorum
                && started.elapsed() < Duration::from_secs(5)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            config
                .xet_token_peak
                .fetch_max(config.xet_token_requests.load(Ordering::SeqCst), Ordering::SeqCst);
            ("404 Not Found", r#"{"error":"no xet in tests"}"#.to_string())
        } else {
            ("404 Not Found", r#"{"error":"unexpected request"}"#.to_string())
        };
        recorded.lock().unwrap().push(request_line);
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = tokio::io::AsyncWriteExt::write_all(&mut sock, response.as_bytes()).await;
    }

    fn test_client(endpoint: String) -> crate::HFClient {
        crate::HFClient::builder()
            .endpoint(endpoint)
            .token("hf_test")
            .retry_max_attempts(0)
            .build()
            .unwrap()
    }

    fn two_file_stream() -> UploadOperationStream {
        Box::pin(futures::stream::iter(
            ["a.txt", "b.txt"].map(|path| Ok(UploadOperation::bytes(path, b"x".as_slice()))),
        ))
    }

    #[derive(Default)]
    struct LifecycleProgress(Mutex<Vec<String>>);

    impl ProgressHandler for LifecycleProgress {
        fn on_progress(&self, event: &ProgressEvent) {
            let name = match event {
                ProgressEvent::Upload(UploadEvent::Committing) => "committing".to_string(),
                ProgressEvent::Upload(UploadEvent::CommitCompleted { .. }) => "commit_completed".to_string(),
                ProgressEvent::Upload(UploadEvent::PullRequestOpened { pr_num, pr_url }) => {
                    format!("pr_opened {pr_num} {pr_url}")
                },
                ProgressEvent::Upload(UploadEvent::Complete) => "complete".to_string(),
                ProgressEvent::Upload(UploadEvent::FilesSkipped { unchanged, ignored }) => {
                    format!("skipped unchanged={unchanged} ignored={ignored}")
                },
                _ => return,
            };
            self.0.lock().unwrap().push(name);
        }
    }

    #[tokio::test]
    async fn pr_is_opened_before_first_commit_and_commit_error_variant_is_preserved() {
        let (endpoint, requests, _) = spawn_hub(HubConfig {
            rejected_commits: usize::MAX,
            ..HubConfig::default()
        })
        .await;
        let capture = Arc::new(LifecycleProgress::default());
        let result = test_client(endpoint.clone())
            .model("owner", "repo")
            .upload_operations_pipeline(
                two_file_stream(),
                UploadOperationsParams {
                    create_pr: true,
                    progress: Some(Progress::from(capture.clone() as Arc<dyn ProgressHandler>)),
                    ..upload_params()
                },
            )
            .await;
        assert!(matches!(result, Err(HFError::Forbidden { .. })), "got {result:?}");
        let requests = requests.lock().unwrap().clone();
        let discussion = requests
            .iter()
            .position(|r| r.starts_with("POST /api/models/owner/repo/discussions "));
        let commit = requests.iter().position(|r| r.contains("/commit/"));
        assert!(discussion.is_some() && discussion < commit, "requests: {requests:?}");
        let commit_line = &requests[commit.unwrap()];
        assert!(commit_line.contains("/commit/refs%2Fpr%2F3"), "{commit_line}");
        assert!(!commit_line.contains("create_pr"), "{commit_line}");
        let events = capture.0.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                format!("pr_opened 3 {endpoint}/owner/repo/discussions/3"),
                "committing".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn create_pr_rejects_non_default_revision() {
        let client = crate::HFClient::builder().endpoint("http://127.0.0.1:9").build().unwrap();
        let result = client
            .model("owner", "repo")
            .upload_operations_pipeline(
                two_file_stream(),
                UploadOperationsParams {
                    revision: Some("dev".to_string()),
                    create_pr: true,
                    ..upload_params()
                },
            )
            .await;
        assert!(matches!(result, Err(HFError::InvalidParameter(_))));
    }

    #[tokio::test]
    async fn invalid_delete_pattern_fails_before_any_request() {
        let client = crate::HFClient::builder().endpoint("http://127.0.0.1:9").build().unwrap();
        let result = client
            .model("owner", "repo")
            .upload_operations_pipeline(
                two_file_stream(),
                UploadOperationsParams {
                    delete_patterns: Some(vec!["a[".to_string()]),
                    ..upload_params()
                },
            )
            .await;
        assert!(
            matches!(&result, Err(HFError::InvalidParameter(message)) if message.contains("\"a[\"")),
            "{result:?}"
        );
    }

    #[derive(Default)]
    struct CaptureProgress(Mutex<Vec<(u64, u64, u64, u64)>>, AtomicUsize);

    impl ProgressHandler for CaptureProgress {
        fn on_progress(&self, event: &ProgressEvent) {
            self.1.fetch_add(1, Ordering::Relaxed);
            if let ProgressEvent::Upload(UploadEvent::Progress {
                bytes_completed,
                total_bytes,
                transfer_bytes_completed,
                transfer_bytes,
                ..
            }) = event
            {
                self.0.lock().unwrap().push((
                    *bytes_completed,
                    *total_bytes,
                    *transfer_bytes_completed,
                    *transfer_bytes,
                ));
            }
        }
    }

    fn progress_event(done: u64, transfer_done: u64) -> ProgressEvent {
        ProgressEvent::Upload(UploadEvent::Progress {
            bytes_completed: done,
            total_bytes: 50,
            bytes_per_sec: None,
            transfer_bytes_completed: transfer_done,
            transfer_bytes: 30,
            transfer_bytes_per_sec: None,
            files: vec![],
        })
    }

    /// Records each event's `bytes_completed` when its delivery returns. The first delivery waits for
    /// `release` (or a timeout) after signalling `started`, so a later event can try to overtake it.
    struct SlowFirstDelivery {
        delivered: Mutex<Vec<u64>>,
        started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    }

    impl ProgressHandler for SlowFirstDelivery {
        fn on_progress(&self, event: &ProgressEvent) {
            let ProgressEvent::Upload(UploadEvent::Progress { bytes_completed, .. }) = event else {
                return;
            };
            let started = self.started.lock().unwrap().take();
            if let Some(started) = started {
                started.send(()).unwrap();
                let release = self.release.lock().unwrap().take().unwrap();
                let _ = release.recv_timeout(Duration::from_millis(300));
            }
            self.delivered.lock().unwrap().push(*bytes_completed);
        }
    }

    #[test]
    fn aggregated_progress_of_concurrent_batches_is_delivered_in_order() {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let handler = Arc::new(SlowFirstDelivery {
            delivered: Mutex::default(),
            started: Mutex::new(Some(started_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(handler.clone())));
        let (_, first) = aggregator.start_batch();
        let (_, second) = aggregator.start_batch();
        let first_delivery = std::thread::spawn(move || first.on_progress(&progress_event(10, 0)));
        started_rx.recv().unwrap();
        second.on_progress(&progress_event(20, 0));
        release_tx.send(()).ok();
        first_delivery.join().unwrap();
        assert_eq!(*handler.delivered.lock().unwrap(), vec![10, 30]);
    }

    #[test]
    fn aggregating_progress_rebases_onto_growing_totals() {
        let capture = Arc::new(CaptureProgress::default());
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(capture.clone())));
        aggregator.add_discovered_bytes(50);
        let (first_id, first) = aggregator.start_batch();
        first.on_progress(&progress_event(10, 5));
        first.on_progress(&progress_event(50, 30));
        aggregator.finish_batch(Some(first_id), 50);
        aggregator.add_discovered_bytes(50);
        let (_, second) = aggregator.start_batch();
        second.on_progress(&progress_event(20, 10));
        let seen = capture.0.lock().unwrap().clone();
        assert_eq!(seen, vec![(10, 50, 5, 30), (50, 50, 30, 30), (50, 50, 30, 30), (70, 100, 40, 60)]);
    }

    #[test]
    fn finishing_a_batch_reports_its_regular_bytes() {
        let capture = Arc::new(CaptureProgress::default());
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(capture.clone())));
        aggregator.add_discovered_bytes(80);
        let (id, batch) = aggregator.start_batch();
        batch.on_progress(&progress_event(30, 20));
        aggregator.finish_batch(Some(id), 50);
        aggregator.finish_batch(None, 30);
        let seen = capture.0.lock().unwrap().clone();
        assert_eq!(seen, vec![(30, 80, 20, 30), (50, 80, 20, 20), (80, 80, 20, 20)]);
    }

    #[test]
    fn aggregating_progress_sums_concurrent_batches() {
        let capture = Arc::new(CaptureProgress::default());
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(capture.clone())));
        aggregator.add_discovered_bytes(100);
        let (_, first) = aggregator.start_batch();
        let (_, second) = aggregator.start_batch();
        first.on_progress(&progress_event(10, 5));
        second.on_progress(&progress_event(20, 10));
        first.on_progress(&progress_event(15, 6));
        let seen = capture.0.lock().unwrap().clone();
        assert_eq!(seen, vec![(10, 100, 5, 30), (30, 100, 15, 60), (35, 100, 16, 60)]);
    }

    #[test]
    fn late_stale_batch_progress_is_ignored() {
        let capture = Arc::new(CaptureProgress::default());
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(capture.clone())));
        aggregator.add_discovered_bytes(50);
        let (id, batch) = aggregator.start_batch();
        batch.on_progress(&progress_event(50, 30));
        batch.on_progress(&progress_event(40, 20));
        aggregator.finish_batch(Some(id), 50);
        let seen = capture.0.lock().unwrap().clone();
        assert_eq!(seen, vec![(50, 50, 30, 30), (50, 50, 30, 30)]);
    }

    #[test]
    fn aggregating_progress_drops_inner_lifecycle_events() {
        let capture = Arc::new(CaptureProgress::default());
        let aggregator = Arc::new(AggregatingProgress::new(Progress::from(capture.clone())));
        let (_, batch) = aggregator.start_batch();
        batch.on_progress(&ProgressEvent::Upload(UploadEvent::Start {
            total_files: 3,
            total_bytes: 100,
        }));
        batch.on_progress(&ProgressEvent::Upload(UploadEvent::Committing));
        batch.on_progress(&ProgressEvent::Upload(UploadEvent::Complete));
        assert_eq!(capture.1.load(Ordering::Relaxed), 0);
    }

    fn commit_files(requests: &Mutex<Vec<String>>) -> Vec<usize> {
        requests
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.contains("/commit/"))
            .filter_map(|r| r.rsplit_once(" files=")?.1.parse().ok())
            .collect()
    }

    fn commit_deletes(requests: &Mutex<Vec<String>>) -> Vec<usize> {
        requests
            .lock()
            .unwrap()
            .iter()
            .filter_map(|r| r.split_once(" deletes=")?.1.split_once(' ')?.0.parse().ok())
            .collect()
    }

    fn commit_count(requests: &Mutex<Vec<String>>) -> usize {
        requests.lock().unwrap().iter().filter(|r| r.contains("/commit/")).count()
    }

    fn sent_any(requests: &Mutex<Vec<String>>, needle: &str) -> bool {
        requests.lock().unwrap().iter().any(|r| r.contains(needle))
    }

    /// Paths of one commit body's entries with the given NDJSON key (`file`, `deletedFile`, ...).
    fn entry_paths(body: &str, key: &str) -> Vec<String> {
        body.lines()
            .skip(1)
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|line| line["key"] == key)
            .map(|line| line["value"]["path"].as_str().unwrap().to_string())
            .collect()
    }

    async fn wait_for_commits(requests: &Mutex<Vec<String>>, count: usize) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while commit_files(requests).len() < count {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("commit did not happen while the stream was still open");
    }

    fn upload_params() -> UploadOperationsParams {
        UploadOperationsParams {
            revision: None,
            commit_message: None,
            commit_description: None,
            create_pr: false,
            parent_commit: None,
            delete_patterns: None,
            delete_root: String::new(),
            gitignore: None,
            progress: None,
        }
    }

    type OperationSender = mpsc::UnboundedSender<HFResult<UploadOperation>>;

    /// Starts an upload fed by a channel; the returned sender keeps the stream open until dropped.
    async fn start_channel_upload(
        max_commit_interval: Duration,
    ) -> (OperationSender, tokio::task::JoinHandle<HFResult<CommitInfo>>, Recorded) {
        let (sender, upload, requests, _) =
            start_tuned_upload(max_commit_interval, INITIAL_COMMIT_SIZE_INDEX, HubConfig::default(), upload_params())
                .await;
        (sender, upload, requests)
    }

    async fn start_tuned_upload(
        max_commit_interval: Duration,
        initial_commit_size_index: usize,
        hub: HubConfig,
        params: UploadOperationsParams,
    ) -> (OperationSender, tokio::task::JoinHandle<HFResult<CommitInfo>>, Recorded, Recorded) {
        let (endpoint, requests, commit_bodies) = spawn_hub(hub).await;
        let client = test_client(endpoint);
        let (sender, receiver) = mpsc::unbounded();
        let upload = tokio::spawn(async move {
            client
                .model("owner", "repo")
                .upload_operations_pipeline_tuned(
                    Box::pin(receiver),
                    params,
                    max_commit_interval,
                    initial_commit_size_index,
                )
                .await
        });
        (sender, upload, requests, commit_bodies)
    }

    /// Runs a whole upload of `paths` (each with content `x`) at the given commit size.
    async fn run_upload(
        paths: Vec<String>,
        initial_commit_size_index: usize,
        hub: HubConfig,
        params: UploadOperationsParams,
    ) -> (HFResult<CommitInfo>, Recorded, Recorded) {
        let (sender, upload, requests, commit_bodies) =
            start_tuned_upload(Duration::from_secs(3600), initial_commit_size_index, hub, params).await;
        for path in paths {
            sender
                .unbounded_send(Ok(UploadOperation::bytes(path, b"x".as_slice())))
                .unwrap();
        }
        drop(sender);
        (upload.await.unwrap(), requests, commit_bodies)
    }

    fn file_names(range: std::ops::Range<usize>) -> Vec<String> {
        range.map(|index| format!("f{index}.txt")).collect()
    }

    fn add_op(index: usize) -> HFResult<UploadOperation> {
        Ok(UploadOperation::bytes(format!("f{index}.txt"), b"x".as_slice()))
    }

    #[tokio::test]
    async fn partial_batch_commits_after_interval_while_stream_stays_open() {
        let (sender, upload, requests) = start_channel_upload(Duration::from_millis(100)).await;
        sender.unbounded_send(add_op(0)).unwrap();
        wait_for_commits(&requests, 1).await;
        assert_eq!(commit_files(&requests), vec![1]);
        drop(sender);
        upload.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn full_batch_commits_without_waiting_for_more_items() {
        let (sender, upload, requests) = start_channel_upload(Duration::from_secs(3600)).await;
        for index in 0..PREUPLOAD_BATCH_SIZE {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        let commit_size = COMMIT_SIZE_SCALE[INITIAL_COMMIT_SIZE_INDEX];
        wait_for_commits(&requests, 1).await;
        assert_eq!(commit_files(&requests), vec![commit_size]);
        drop(sender);
        upload.await.unwrap().unwrap();
        assert_eq!(commit_files(&requests), vec![commit_size, PREUPLOAD_BATCH_SIZE - commit_size]);
    }

    #[tokio::test]
    async fn eof_after_flushed_batch_makes_no_empty_commit() {
        let (sender, upload, requests) = start_channel_upload(Duration::from_millis(100)).await;
        sender.unbounded_send(add_op(0)).unwrap();
        wait_for_commits(&requests, 1).await;
        drop(sender);
        let info = upload.await.unwrap().unwrap();
        assert_eq!(info.commit_oid.as_deref(), Some("abc"));
        assert_eq!(commit_files(&requests), vec![1]);
        assert!(!sent_any(&requests, "/commits/"), "{requests:?}");
    }

    fn commit_header(body: &str) -> serde_json::Value {
        let header: serde_json::Value = serde_json::from_str(body.lines().next().unwrap()).unwrap();
        header["value"].clone()
    }

    const SMALLEST_COMMIT_SIZE_INDEX: usize = 0;

    #[tokio::test]
    async fn stream_error_drops_batch_not_yet_sent() {
        let hub = HubConfig {
            commit_delay: Duration::from_secs(30),
            ..HubConfig::default()
        };
        let (sender, upload, requests, _) =
            start_tuned_upload(Duration::from_secs(3600), SMALLEST_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        // One file past the target, so the stream error is read while the full batch is still being prepared.
        for index in 0..=COMMIT_SIZE_SCALE[0] {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        sender.unbounded_send(Err(HFError::Other("stream broke".to_string()))).unwrap();
        let result = tokio::time::timeout(Duration::from_secs(5), upload)
            .await
            .expect("upload waited for a commit instead of failing")
            .unwrap();
        assert!(matches!(&result, Err(HFError::Other(message)) if message == "stream broke"), "got {result:?}");
        assert_eq!(commit_count(&requests), 0);
    }

    #[tokio::test]
    async fn stream_error_lets_in_flight_commit_land_and_drops_queued_batch() {
        let commit_requests = Arc::new(AtomicUsize::new(0));
        let hub = HubConfig {
            commit_delay: Duration::from_millis(500),
            commit_requests_received: commit_requests.clone(),
            ..HubConfig::default()
        };
        let (sender, upload, requests, _) =
            start_tuned_upload(Duration::from_secs(3600), SMALLEST_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        let batch_size = COMMIT_SIZE_SCALE[0];
        for index in 0..batch_size {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while commit_requests.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("first commit was never sent");
        for index in batch_size..2 * batch_size {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        sender.unbounded_send(Err(HFError::Other("stream broke".to_string()))).unwrap();
        let result = upload.await.unwrap();
        assert!(matches!(&result, Err(HFError::Other(message)) if message == "stream broke"), "got {result:?}");
        assert_eq!(commit_files(&requests), vec![batch_size]);
        assert_eq!(commit_requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn invalid_path_in_stream_fails_the_upload() {
        let (sender, upload, requests, _) = start_tuned_upload(
            Duration::from_secs(3600),
            INITIAL_COMMIT_SIZE_INDEX,
            HubConfig::default(),
            upload_params(),
        )
        .await;
        sender
            .unbounded_send(Ok(UploadOperation::bytes("a/../b", b"x".as_slice())))
            .unwrap();
        let result = upload.await.unwrap();
        assert!(matches!(result, Err(HFError::InvalidParameter(_))), "{result:?}");
        assert_eq!(commit_count(&requests), 0);
    }

    #[tokio::test]
    async fn exactly_target_files_emit_committing_once_before_complete() {
        let capture = Arc::new(LifecycleProgress::default());
        let params = UploadOperationsParams {
            progress: Some(Progress::from(capture.clone() as Arc<dyn ProgressHandler>)),
            ..upload_params()
        };
        let target = COMMIT_SIZE_SCALE[INITIAL_COMMIT_SIZE_INDEX];
        let (result, requests, _) =
            run_upload(file_names(0..target), INITIAL_COMMIT_SIZE_INDEX, HubConfig::default(), params).await;
        result.unwrap();
        assert_eq!(commit_files(&requests), vec![target]);
        let events = capture.0.lock().unwrap().clone();
        assert_eq!(events, vec!["committing", "commit_completed", "complete"]);
    }

    #[tokio::test]
    async fn batch_at_small_target_commits_without_waiting_for_chunk_or_deadline() {
        let (sender, upload, requests, _) = start_tuned_upload(
            Duration::from_secs(3600),
            SMALLEST_COMMIT_SIZE_INDEX,
            HubConfig::default(),
            upload_params(),
        )
        .await;
        for index in 0..COMMIT_SIZE_SCALE[0] {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        wait_for_commits(&requests, 1).await;
        assert_eq!(commit_files(&requests), vec![COMMIT_SIZE_SCALE[0]]);
        drop(sender);
        upload.await.unwrap().unwrap();
        assert_eq!(commit_files(&requests), vec![COMMIT_SIZE_SCALE[0]]);
    }

    #[tokio::test]
    async fn failed_commit_is_resplit_at_lowered_target_with_deletes_in_last_piece() {
        let hub = HubConfig {
            rejected_commits: 2,
            reject_status: "500 Internal Server Error",
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["old.txt".to_string()]),
            ..upload_params()
        };
        let initial_index = 2;
        // One under the target, so the adds and the delete start out as a single commit.
        let files = COMMIT_SIZE_SCALE[initial_index] - 1;
        let (result, requests, _) = run_upload(file_names(0..files), initial_index, hub, params).await;
        result.unwrap();
        let lowered = COMMIT_SIZE_SCALE[initial_index - 1];
        let lowest = COMMIT_SIZE_SCALE[initial_index - 2];
        assert_eq!(commit_files(&requests), vec![lowest, lowest, lowered - 2 * lowest, files - lowered]);
        assert_eq!(commit_deletes(&requests), vec![0, 0, 0, 1]);
    }

    /// Stream source whose `blocking_open`-th read (0-based) waits until `barrier` is reached by every
    /// source sharing it, so reading these sources one at a time never finishes.
    struct RendezvousFactory {
        barrier: Arc<tokio::sync::Barrier>,
        blocking_open: usize,
        opens: AtomicUsize,
    }

    impl crate::repository::StreamFactory for RendezvousFactory {
        fn open(&self) -> crate::repository::SourceByteStream {
            let barrier =
                (self.opens.fetch_add(1, Ordering::SeqCst) == self.blocking_open).then(|| self.barrier.clone());
            Box::pin(futures::stream::once(async move {
                if let Some(barrier) = barrier {
                    barrier.wait().await;
                }
                Ok(bytes::Bytes::from_static(b"x"))
            }))
        }
    }

    /// Uploads two rendezvous sources that block on their `blocking_open`-th read, failing if those
    /// reads happen one at a time.
    async fn upload_rendezvous_sources(blocking_open: usize, hub: HubConfig) {
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let (sender, upload, requests, _) =
            start_tuned_upload(Duration::from_secs(3600), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        for index in 0..2 {
            let factory = Arc::new(RendezvousFactory {
                barrier: barrier.clone(),
                blocking_open,
                opens: AtomicUsize::new(0),
            });
            sender
                .unbounded_send(Ok(UploadOperation::new(
                    format!("s{index}.bin"),
                    AddSource::stream(crate::repository::StreamSource::new(factory, 1)),
                )))
                .unwrap();
        }
        drop(sender);
        tokio::time::timeout(Duration::from_secs(10), upload)
            .await
            .expect("sources were read one at a time")
            .unwrap()
            .unwrap();
        assert_eq!(commit_files(&requests), vec![2]);
    }

    #[tokio::test]
    async fn chunk_sources_are_sampled_concurrently() {
        upload_rendezvous_sources(0, HubConfig::default()).await;
    }

    #[tokio::test]
    async fn regular_files_are_hashed_concurrently_for_the_unchanged_check() {
        let hub = HubConfig {
            remote_oids: ["s0.bin", "s1.bin"].map(|path| (path.to_string(), "0".repeat(40))).into(),
            ..HubConfig::default()
        };
        upload_rendezvous_sources(1, hub).await;
    }

    #[tokio::test]
    async fn classify_chunk_preserves_order_under_concurrent_sampling() {
        let (sender, upload, _, commit_bodies) = start_tuned_upload(
            Duration::from_secs(3600),
            INITIAL_COMMIT_SIZE_INDEX,
            HubConfig::default(),
            upload_params(),
        )
        .await;
        let paths: Vec<String> = (0..40).map(|index| format!("f{index:02}.bin")).collect();
        for (index, path) in paths.iter().enumerate() {
            let size = if index % 2 == 0 { 1 << 20 } else { 1 };
            sender
                .unbounded_send(Ok(UploadOperation::bytes(path.clone(), vec![b'x'; size])))
                .unwrap();
        }
        drop(sender);
        upload.await.unwrap().unwrap();
        let committed: Vec<String> = commit_bodies
            .lock()
            .unwrap()
            .iter()
            .flat_map(|body| entry_paths(body, "file"))
            .collect();
        assert_eq!(committed, paths);
    }

    async fn preupload_gitignores(operations: Vec<UploadOperation>) -> Vec<Option<String>> {
        let hub = HubConfig::default();
        let preupload_bodies = hub.preupload_bodies.clone();
        let (sender, upload, _, _) =
            start_tuned_upload(Duration::from_secs(3600), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        for operation in operations {
            sender.unbounded_send(Ok(operation)).unwrap();
        }
        drop(sender);
        upload.await.unwrap().unwrap();
        let bodies = preupload_bodies.lock().unwrap().clone();
        assert!(!bodies.is_empty());
        bodies
            .iter()
            .map(|body| body.get("gitIgnore").map(|value| value.as_str().unwrap().to_string()))
            .collect()
    }

    #[tokio::test]
    async fn uploaded_gitignore_is_forwarded_to_preupload() {
        let gitignores = preupload_gitignores(vec![
            UploadOperation::bytes(".gitignore", b"*.log\n".as_slice()),
            UploadOperation::bytes("a.txt", b"a".as_slice()),
        ])
        .await;
        assert!(gitignores.iter().all(|gitignore| gitignore.as_deref() == Some("*.log\n")), "{gitignores:?}");
    }

    #[tokio::test]
    async fn preupload_advertises_xet_upload_mode() {
        let hub = HubConfig::default();
        let preupload_bodies = hub.preupload_bodies.clone();
        let (sender, upload, _, _) =
            start_tuned_upload(Duration::from_secs(3600), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        sender
            .unbounded_send(Ok(UploadOperation::bytes("a.txt", b"a".as_slice())))
            .unwrap();
        drop(sender);
        upload.await.unwrap().unwrap();
        let bodies = preupload_bodies.lock().unwrap().clone();
        assert!(!bodies.is_empty());
        assert!(
            bodies
                .iter()
                .all(|body| body["supportsXetUploadMode"] == serde_json::Value::Bool(true)),
            "{bodies:?}"
        );
    }

    #[tokio::test]
    async fn preupload_omits_gitignore_when_not_uploaded() {
        let gitignores = preupload_gitignores(vec![
            UploadOperation::bytes("sub/.gitignore", b"*.log\n".as_slice()),
            UploadOperation::bytes("a.txt", b"a".as_slice()),
        ])
        .await;
        assert!(gitignores.iter().all(Option::is_none), "{gitignores:?}");
    }

    async fn upload_folder_preupload_gitignores(path_in_repo: &str) -> Vec<Option<String>> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(".github")).unwrap();
        for index in 0..PREUPLOAD_BATCH_SIZE + 10 {
            std::fs::write(dir.path().join(format!(".github/f{index:04}.yml")), b"x").unwrap();
        }
        std::fs::write(dir.path().join(".gitignore"), b"*.log\n").unwrap();
        let hub = HubConfig::default();
        let preupload_bodies = hub.preupload_bodies.clone();
        let (endpoint, _, _) = spawn_hub(hub).await;
        test_client(endpoint)
            .model("owner", "repo")
            .upload_folder()
            .folder_path(dir.path())
            .path_in_repo(path_in_repo)
            .send()
            .await
            .unwrap();
        let bodies = preupload_bodies.lock().unwrap().clone();
        assert!(bodies.len() >= 2, "{}", bodies.len());
        bodies
            .iter()
            .map(|body| body.get("gitIgnore").map(|value| value.as_str().unwrap().to_string()))
            .collect()
    }

    #[tokio::test]
    async fn upload_folder_forwards_root_gitignore_from_the_first_preupload() {
        let gitignores = upload_folder_preupload_gitignores("").await;
        assert!(gitignores.iter().all(|gitignore| gitignore.as_deref() == Some("*.log\n")), "{gitignores:?}");
    }

    #[tokio::test]
    async fn upload_folder_into_subfolder_does_not_forward_gitignore() {
        let gitignores = upload_folder_preupload_gitignores("data").await;
        assert!(gitignores.iter().all(Option::is_none), "{gitignores:?}");
    }

    async fn pull_request_description(description: Option<&str>) -> serde_json::Value {
        let hub = HubConfig::default();
        let discussion_bodies = hub.discussion_bodies.clone();
        let (endpoint, _, _) = spawn_hub(hub).await;
        test_client(endpoint)
            .model("owner", "repo")
            .upload_operations_pipeline(
                two_file_stream(),
                UploadOperationsParams {
                    create_pr: true,
                    commit_description: description.map(str::to_owned),
                    ..upload_params()
                },
            )
            .await
            .unwrap();
        let bodies = discussion_bodies.lock().unwrap().clone();
        assert_eq!(bodies.len(), 1);
        bodies[0]["description"].clone()
    }

    #[tokio::test]
    async fn pull_request_gets_a_default_description() {
        for description in [None, Some("  ")] {
            assert_eq!(
                pull_request_description(description).await,
                "Pull Request opened with the [hf-hub Rust library](https://docs.rs/hf-hub)",
                "{description:?}"
            );
        }
        assert_eq!(pull_request_description(Some(" Adds data \n")).await, "Adds data");
    }

    #[tokio::test]
    async fn create_commit_forwards_gitignore_to_preupload() {
        let hub = HubConfig::default();
        let preupload_bodies = hub.preupload_bodies.clone();
        let (endpoint, _, _) = spawn_hub(hub).await;
        test_client(endpoint)
            .model("owner", "repo")
            .create_commit()
            .operations(vec![
                CommitOperation::add_bytes(".gitignore", b"*.log\n".as_slice()),
                CommitOperation::add_bytes("a.txt", b"a".as_slice()),
            ])
            .commit_message("c")
            .send()
            .await
            .unwrap();
        let bodies = preupload_bodies.lock().unwrap().clone();
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0]["gitIgnore"], "*.log\n");
    }

    #[tokio::test]
    async fn missing_preupload_entry_is_an_error() {
        let hub = HubConfig {
            drop_from_preupload: vec!["f1.txt"],
            ..HubConfig::default()
        };
        let (result, requests, _) = run_upload(file_names(0..3), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        assert!(
            matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("f1.txt")),
            "{result:?}"
        );
        assert_eq!(commit_count(&requests), 0);
    }

    #[tokio::test]
    async fn lfs_uploads_of_consecutive_batches_run_concurrently() {
        let hub = HubConfig {
            lfs_paths: vec!["f0.txt", "f20.txt", "f40.txt"],
            xet_token_quorum: 3,
            ..HubConfig::default()
        };
        let peak = hub.xet_token_peak.clone();
        let (result, requests, _) =
            run_upload(file_names(0..3 * COMMIT_SIZE_SCALE[0]), SMALLEST_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        assert!(result.is_err(), "{result:?}");
        assert_eq!(peak.load(Ordering::SeqCst), 3, "three batches did not upload at once");
        assert_eq!(commit_count(&requests), 0);
    }

    /// Stream source of `chunks` 1 KiB chunks counting every chunk pulled across all reads.
    struct CountingFactory {
        chunks: usize,
        pulled: Arc<AtomicUsize>,
    }

    impl crate::repository::StreamFactory for CountingFactory {
        fn open(&self) -> crate::repository::SourceByteStream {
            let pulled = self.pulled.clone();
            Box::pin(futures::stream::iter(0..self.chunks).map(move |_| {
                pulled.fetch_add(1, Ordering::SeqCst);
                Ok(bytes::Bytes::from(vec![b'x'; 1024]))
            }))
        }
    }

    #[tokio::test]
    async fn lfs_sources_are_only_sampled_before_upload() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let factory = Arc::new(CountingFactory {
            chunks: 64,
            pulled: pulled.clone(),
        });
        let hub = HubConfig {
            lfs_paths: vec!["big.bin"],
            ..HubConfig::default()
        };
        let (sender, upload, requests, _) =
            start_tuned_upload(Duration::from_secs(3600), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        sender
            .unbounded_send(Ok(UploadOperation::new(
                "big.bin",
                AddSource::stream(crate::repository::StreamSource::new(factory, 64 * 1024)),
            )))
            .unwrap();
        drop(sender);
        assert!(upload.await.unwrap().is_err());
        assert_eq!(pulled.load(Ordering::SeqCst), 1);
        assert!(!sent_any(&requests, "/info/lfs/objects/batch"), "{requests:?}");
    }

    #[tokio::test]
    async fn skipped_files_are_reported() {
        let hub = HubConfig {
            remote_oids: HashMap::from([(
                "f0.txt".to_string(),
                "c1b0730e0133447badcfd47fd144e254807b06e1".to_string(),
            )]),
            ignored: vec!["f1.txt"],
            ..HubConfig::default()
        };
        let capture = Arc::new(LifecycleProgress::default());
        let params = UploadOperationsParams {
            progress: Some(Progress::from(capture.clone() as Arc<dyn ProgressHandler>)),
            ..upload_params()
        };
        let (result, _, _) = run_upload(file_names(0..3), INITIAL_COMMIT_SIZE_INDEX, hub, params).await;
        result.unwrap();
        let events = capture.0.lock().unwrap().clone();
        assert!(events.contains(&"skipped unchanged=1 ignored=1".to_string()), "{events:?}");
    }

    fn pending_lfs(path: &str, remote_oid: Option<&str>) -> PendingLfs {
        PendingLfs {
            path_in_repo: path.to_string(),
            size: 3,
            remote_oid: remote_oid.map(str::to_string),
            xet_mode: false,
        }
    }

    fn pending_xet(path: &str, remote_xet_hash: Option<&str>) -> PendingLfs {
        PendingLfs {
            xet_mode: true,
            ..pending_lfs(path, remote_xet_hash)
        }
    }

    #[test]
    fn resolved_lfs_drops_files_whose_uploaded_sha256_matches_the_remote() {
        let infos = vec![
            XetFileInfo::new_with_sha256("h0".to_string(), 3, "same".to_string()),
            XetFileInfo::new_with_sha256("h1".to_string(), 3, "new".to_string()),
            XetFileInfo::new_with_sha256("h2".to_string(), 3, "fresh".to_string()),
        ];
        let pending = vec![
            pending_lfs("a.bin", Some("same")),
            pending_lfs("b.bin", Some("old")),
            pending_lfs("c.bin", None),
        ];
        let resolved = resolve_lfs_uploads(pending, infos).unwrap();
        assert_eq!(resolved.unchanged, 1);
        let paths: Vec<&str> = resolved
            .adds
            .iter()
            .map(|operation| match operation {
                CommitOperation::Add { path_in_repo, .. } => path_in_repo.as_str(),
                CommitOperation::Delete { .. } => panic!("unexpected delete"),
            })
            .collect();
        assert_eq!(paths, ["b.bin", "c.bin"]);
        assert_eq!(resolved.uploaded["b.bin"], (LargeFileOid::Sha256("new".to_string()), 3));
        assert!(!resolved.uploaded.contains_key("a.bin"));
    }

    #[test]
    fn resolved_xet_mode_files_use_the_xet_hash_without_sha256() {
        let infos = vec![
            XetFileInfo::new("same".to_string(), 3),
            XetFileInfo::new("new".to_string(), 3),
            XetFileInfo::new("fresh".to_string(), 3),
        ];
        let pending = vec![
            pending_xet("a.bin", Some("same")),
            pending_xet("b.bin", Some("old")),
            pending_xet("c.bin", None),
        ];
        let resolved = resolve_lfs_uploads(pending, infos).unwrap();
        assert_eq!(resolved.unchanged, 1);
        assert!(!resolved.uploaded.contains_key("a.bin"));
        assert_eq!(resolved.uploaded["b.bin"], (LargeFileOid::Xet("new".to_string()), 3));
        assert_eq!(resolved.uploaded["c.bin"], (LargeFileOid::Xet("fresh".to_string()), 3));
    }

    #[test]
    fn resolved_lfs_requires_a_sha256_per_file() {
        let missing_sha = vec![XetFileInfo::new("h0".to_string(), 3)];
        assert!(resolve_lfs_uploads(vec![pending_lfs("a.bin", None)], missing_sha).is_err());
        assert!(resolve_lfs_uploads(vec![pending_lfs("a.bin", None)], Vec::new()).is_err());
    }

    #[tokio::test]
    async fn non_retryable_commit_error_is_returned_without_resplitting() {
        for reject_status in [
            "400 Bad Request",
            "403 Forbidden",
            "409 Conflict",
            "412 Precondition Failed",
            "422 Unprocessable Entity",
        ] {
            let hub = HubConfig {
                rejected_commits: 1,
                reject_status,
                ..HubConfig::default()
            };
            let initial_index = 2;
            let (result, requests, _) =
                run_upload(file_names(0..COMMIT_SIZE_SCALE[initial_index]), initial_index, hub, upload_params()).await;
            assert!(result.is_err(), "{reject_status}");
            assert_eq!(commit_count(&requests), 1, "{reject_status}");
        }
    }

    #[tokio::test]
    async fn later_commits_are_numbered_parts_and_only_first_sends_parent() {
        let params = UploadOperationsParams {
            parent_commit: Some("sha0".to_string()),
            commit_message: Some("Add data".to_string()),
            ..upload_params()
        };
        let (sender, upload, requests, commit_bodies) =
            start_tuned_upload(Duration::from_secs(3600), SMALLEST_COMMIT_SIZE_INDEX, HubConfig::default(), params)
                .await;
        for index in 0..COMMIT_SIZE_SCALE[0] {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        wait_for_commits(&requests, 1).await;
        sender.unbounded_send(add_op(COMMIT_SIZE_SCALE[0])).unwrap();
        drop(sender);
        upload.await.unwrap().unwrap();
        let headers: Vec<serde_json::Value> = commit_bodies.lock().unwrap().iter().map(|b| commit_header(b)).collect();
        assert_eq!(headers.len(), 2);
        assert_eq!(headers[0]["summary"], "Add data");
        assert_eq!(headers[0]["parentCommit"], "sha0");
        assert_eq!(headers[1]["summary"], "Add data (part 2)");
        assert!(headers[1].get("parentCommit").is_none(), "{}", headers[1]);
    }

    #[tokio::test]
    async fn delete_only_upload_makes_one_deletes_only_commit() {
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["*.txt".to_string()]),
            ..upload_params()
        };
        let (result, requests, _) =
            run_upload(Vec::new(), INITIAL_COMMIT_SIZE_INDEX, HubConfig::default(), params).await;
        result.unwrap();
        assert_eq!(commit_files(&requests), vec![0]);
        assert_eq!(commit_deletes(&requests), vec![1]);
    }

    #[tokio::test]
    async fn long_delete_list_is_split_and_resplit_on_failure() {
        let deleted = 2 * COMMIT_SIZE_SCALE[1] + 5;
        let hub = HubConfig {
            tree: (0..deleted).map(|index| &*format!("old{index}.txt").leak()).collect(),
            rejected_commits: 1,
            reject_status: "500 Internal Server Error",
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["*.txt".to_string()]),
            ..upload_params()
        };
        let (result, requests, _) = run_upload(Vec::new(), 1, hub, params).await;
        result.unwrap();
        let lowest = COMMIT_SIZE_SCALE[0];
        let resplit = COMMIT_SIZE_SCALE[1] / lowest;
        let mut expected = vec![lowest; resplit];
        expected.push(COMMIT_SIZE_SCALE[1] - resplit * lowest);
        expected.retain(|&count| count > 0);
        expected.extend([COMMIT_SIZE_SCALE[1], 5]);
        assert_eq!(commit_deletes(&requests), expected);
        assert_eq!(commit_deletes(&requests).iter().sum::<usize>(), deleted);
    }

    #[tokio::test]
    async fn deletes_land_in_final_commit_only_and_skip_reuploaded_paths() {
        let hub = HubConfig {
            tree: vec![".gitattributes", "old.txt", "f3.txt", "f25.txt"],
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            parent_commit: Some("sha0".to_string()),
            delete_patterns: Some(vec!["*".to_string()]),
            ..upload_params()
        };
        let files = COMMIT_SIZE_SCALE[0] + 10;
        let (result, requests, commit_bodies) =
            run_upload(file_names(0..files), SMALLEST_COMMIT_SIZE_INDEX, hub, params).await;
        result.unwrap();
        assert_eq!(commit_files(&requests), vec![COMMIT_SIZE_SCALE[0], 10]);
        let bodies = commit_bodies.lock().unwrap().clone();
        assert!(entry_paths(&bodies[0], "deletedFile").is_empty());
        assert_eq!(entry_paths(&bodies[1], "deletedFile"), ["old.txt"]);
        assert_eq!(commit_header(&bodies[0])["parentCommit"], "sha0");
    }

    #[tokio::test]
    async fn gitattributes_is_never_deleted() {
        let hub = HubConfig {
            tree: vec![".gitattributes", "old.txt", "sub/.gitattributes"],
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["*".to_string()]),
            ..upload_params()
        };
        let (result, _, commit_bodies) = run_upload(Vec::new(), INITIAL_COMMIT_SIZE_INDEX, hub, params).await;
        result.unwrap();
        let bodies = commit_bodies.lock().unwrap().clone();
        assert_eq!(bodies.len(), 1);
        assert_eq!(entry_paths(&bodies[0], "deletedFile"), ["old.txt", "sub/.gitattributes"]);
    }

    #[tokio::test]
    async fn delete_patterns_match_relative_to_delete_root() {
        let hub = HubConfig {
            tree: vec![
                "a.bin",
                "sub/a.bin",
                "sub/x/b.bin",
                "sub/keep.txt",
                "subdir/c.bin",
                "sub/logs/l.txt",
            ],
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["*.bin".to_string(), "logs/".to_string()]),
            delete_root: "sub/".to_string(),
            ..upload_params()
        };
        let (result, _, commit_bodies) = run_upload(Vec::new(), INITIAL_COMMIT_SIZE_INDEX, hub, params).await;
        result.unwrap();
        let bodies = commit_bodies.lock().unwrap().clone();
        assert_eq!(entry_paths(&bodies[0], "deletedFile"), ["sub/a.bin", "sub/logs/l.txt", "sub/x/b.bin"]);
    }

    #[tokio::test]
    async fn failure_before_final_commit_deletes_nothing() {
        let params = UploadOperationsParams {
            delete_patterns: Some(vec!["*".to_string()]),
            ..upload_params()
        };
        let (sender, upload, requests, commit_bodies) =
            start_tuned_upload(Duration::from_secs(3600), SMALLEST_COMMIT_SIZE_INDEX, HubConfig::default(), params)
                .await;
        for index in 0..=COMMIT_SIZE_SCALE[0] {
            sender.unbounded_send(add_op(index)).unwrap();
        }
        wait_for_commits(&requests, 1).await;
        sender.unbounded_send(Err(HFError::Other("stream broke".to_string()))).unwrap();
        assert!(upload.await.unwrap().is_err());
        assert_eq!(commit_files(&requests), vec![COMMIT_SIZE_SCALE[0]]);
        let bodies = commit_bodies.lock().unwrap().clone();
        assert!(bodies.iter().all(|body| entry_paths(body, "deletedFile").is_empty()));
    }

    #[tokio::test]
    async fn unchanged_and_ignored_files_are_not_committed() {
        let remote_x = super::super::git_blob_sha1(&AddSource::bytes(b"x".as_slice()), 1)
            .await
            .unwrap();
        let hub = HubConfig {
            remote_oids: HashMap::from([("f0.txt".to_string(), remote_x), ("f1.txt".to_string(), "0".repeat(40))]),
            ignored: vec!["f2.txt"],
            ..HubConfig::default()
        };
        let (result, _, commit_bodies) =
            run_upload(file_names(0..4), INITIAL_COMMIT_SIZE_INDEX, hub, upload_params()).await;
        result.unwrap();
        let bodies = commit_bodies.lock().unwrap().clone();
        assert_eq!(bodies.len(), 1);
        assert_eq!(entry_paths(&bodies[0], "file"), ["f1.txt", "f3.txt"]);
    }

    #[tokio::test]
    async fn fully_unchanged_upload_makes_no_commit_and_opens_no_pr() {
        let remote_x = super::super::git_blob_sha1(&AddSource::bytes(b"x".as_slice()), 1)
            .await
            .unwrap();
        let hub = HubConfig {
            remote_oids: file_names(0..30).into_iter().map(|path| (path, remote_x.clone())).collect(),
            ..HubConfig::default()
        };
        let params = UploadOperationsParams {
            create_pr: true,
            ..upload_params()
        };
        let (result, requests, _) = run_upload(file_names(0..30), SMALLEST_COMMIT_SIZE_INDEX, hub, params).await;
        let info = result.unwrap();
        assert_eq!(info.commit_oid.as_deref(), Some("head0"));
        assert_eq!(info.pr_num, None);
        assert_eq!(commit_count(&requests), 0);
        assert!(!sent_any(&requests, "/discussions"), "{requests:?}");
    }

    #[tokio::test]
    async fn empty_upload_returns_head_without_commit_or_pr() {
        let params = UploadOperationsParams {
            create_pr: true,
            ..upload_params()
        };
        let (result, requests, _) =
            run_upload(Vec::new(), INITIAL_COMMIT_SIZE_INDEX, HubConfig::default(), params).await;
        let info = result.unwrap();
        assert_eq!(info.commit_oid.as_deref(), Some("head0"));
        assert_eq!(info.pr_num, None);
        assert_eq!(commit_count(&requests), 0);
        assert!(!sent_any(&requests, "/discussions"), "{requests:?}");
        assert!(sent_any(&requests, "/commits/main"), "{requests:?}");
    }

    fn folder_with_files(count: usize) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for index in 0..count {
            std::fs::write(dir.path().join(format!("f{index:04}.txt")), b"x").unwrap();
        }
        dir
    }

    #[tokio::test]
    async fn upload_folder_streams_a_multi_chunk_walk_into_several_commits() {
        let files = 3 * PREUPLOAD_BATCH_SIZE;
        let dir = folder_with_files(files);
        let (endpoint, requests, commit_bodies) = spawn_hub(HubConfig::default()).await;
        test_client(endpoint)
            .model("owner", "repo")
            .upload_folder()
            .folder_path(dir.path())
            .path_in_repo("data")
            .send()
            .await
            .unwrap();
        let commits = commit_files(&requests);
        assert!(commits.len() >= 2, "{commits:?}");
        assert_eq!(commits.iter().sum::<usize>(), files);
        let committed: Vec<String> = commit_bodies
            .lock()
            .unwrap()
            .iter()
            .flat_map(|body| entry_paths(body, "file"))
            .collect();
        let expected: Vec<String> = (0..files).map(|index| format!("data/f{index:04}.txt")).collect();
        assert_eq!(committed, expected);
    }

    #[tokio::test]
    async fn upload_folder_missing_folder_fails_before_any_request() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        let (endpoint, requests, _) = spawn_hub(HubConfig::default()).await;
        let capture = Arc::new(LifecycleProgress::default());
        let result = test_client(endpoint)
            .model("owner", "repo")
            .upload_folder()
            .folder_path(&missing)
            .delete_patterns(vec!["*".to_string()])
            .progress(capture.clone())
            .send()
            .await;
        assert!(
            matches!(&result, Err(HFError::InvalidParameter(message)) if message.contains(&*missing.to_string_lossy())),
            "{result:?}"
        );
        assert!(requests.lock().unwrap().is_empty(), "{:?}", requests.lock().unwrap());
        assert!(capture.0.lock().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn upload_folder_walk_error_makes_no_deletes_and_names_the_path() {
        use std::os::unix::fs::PermissionsExt;
        let dir = folder_with_files(2 * PREUPLOAD_BATCH_SIZE + 10);
        let locked = dir.path().join("z_locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("inner.txt"), b"x").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read_dir(&locked).is_ok() {
            return;
        }
        let (endpoint, _, commit_bodies) = spawn_hub(HubConfig::default()).await;
        let result = test_client(endpoint)
            .model("owner", "repo")
            .upload_folder()
            .folder_path(dir.path())
            .delete_patterns(vec!["*".to_string()])
            .send()
            .await;
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(matches!(&result, Err(HFError::LocalIo { path, .. }) if path == &locked), "{result:?}");
        let bodies = commit_bodies.lock().unwrap().clone();
        assert!(bodies.iter().all(|body| entry_paths(body, "deletedFile").is_empty()));
    }
}
