//! Progress reporting for upload and download operations.
//!
//! Implement [`ProgressHandler`] and pass the handler to the `.progress(...)` setter on any
//! method builder that supports progress reporting (upload, download, snapshot download,
//! `create_commit`, bucket sync, etc.). Each `.progress(...)` argument is converted to [`Progress`]
//! via [`Into`]: an owned handler, an `Arc<H>`, [`Progress::new`], or a [`Progress`] value. When no handler is set,
//! the library emits nothing — there is no runtime cost.
//!
//! # Event model
//!
//! Every operation that supports progress emits a stream of [`ProgressEvent`]s
//! framed by a `Start` event and a `Complete` event. If the operation returns
//! an error, `Complete` is **not** emitted — consumers should rely on the
//! returned `Result` for operation success, not on observing `Complete`.
//!
//! Upload and download events are distinct enums ([`UploadEvent`] and
//! [`DownloadEvent`]) wrapped in a [`ProgressEvent`] discriminator. An
//! individual operation only emits one variant family (e.g., `create_commit`
//! only emits `Upload(*)`, `snapshot_download` only emits `Download(*)`).
//!
//! ## Upload event sequence
//!
//! ```text
//!   Start ──┐
//!           │ (silent preflight: preupload API, LFS classification)
//!   Progress ── Progress ── … ── Progress
//!           │ (active upload — poll loop fires ~every 100ms)
//!   Committing
//!           │ (silent: commit API round-trip)
//!   Complete
//! ```
//!
//! `upload_folder` may split the upload into several commits, and upload the next batches while one
//! is committed, so `Progress` aggregates every batch in flight. It reports `PullRequestOpened` once
//! when `create_pr` opens a pull request (before its first commit), `FilesSkipped` whenever unchanged
//! or ignored files are left out, and `CommitCompleted` after every commit, including the final one.
//! `Committing` is emitted once:
//! before the final batch's commit(s) when the end of the input is already known, otherwise right
//! after the last `CommitCompleted`:
//!
//! ```text
//!   Start ── [PullRequestOpened] ── Progress … ── CommitCompleted ── Progress … ── CommitCompleted
//!       ── … ── Committing ── CommitCompleted ── Complete
//! ```
//!
//! ## Download event sequence
//!
//! ```text
//!   Start ──┐
//!           │ (HEAD fan-out may precede this for snapshot downloads)
//!   Progress ── Progress ── … ── AggregateProgress ── Progress ── …
//!           │ (Progress = per-file deltas; AggregateProgress = aggregate
//!           │  totals. Either or both, interleaved.)
//!   Complete
//! ```
//!
//! `AggregateProgress` keeps logical file bytes separate from network transfer bytes and
//! rates. Use the transfer fields to show activity while reconstruction is still at zero;
//! do not add the two byte counts together. HTTP downloads emit it from the byte-stream
//! path; xet batches emit it from their polling loop.
//!
//! # Implementing a handler
//!
//! ```
//! use std::sync::Arc;
//!
//! use hf_hub::progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler, UploadEvent};
//!
//! struct PrintHandler;
//!
//! impl ProgressHandler for PrintHandler {
//!     fn on_progress(&self, event: &ProgressEvent) {
//!         match event {
//!             ProgressEvent::Upload(UploadEvent::Start {
//!                 total_files,
//!                 total_bytes,
//!             }) => {
//!                 println!("Uploading {total_files} file(s), {total_bytes} bytes");
//!             },
//!             ProgressEvent::Upload(UploadEvent::Progress {
//!                 bytes_completed,
//!                 total_bytes,
//!                 ..
//!             }) => {
//!                 println!("  {bytes_completed}/{total_bytes}");
//!             },
//!             ProgressEvent::Upload(UploadEvent::Committing) => {
//!                 println!("Committing...");
//!             },
//!             ProgressEvent::Upload(UploadEvent::Complete) => {
//!                 println!("Done.");
//!             },
//!             _ => {},
//!         }
//!     }
//! }
//! ```
//!
//! # Thread safety and performance contract
//!
//! [`ProgressHandler`] requires `Send + Sync` because the library may invoke
//! `on_progress` from arbitrary tokio tasks, including background poll loops
//! running on ~100ms tick intervals during active transfers. Implementations
//! should:
//!
//! - **Never block.** Blocking `on_progress` blocks the emitting task, which for upload/download poll loops means
//!   delaying subsequent progress observations. For network streams the library calls `on_progress` on the stream-read
//!   path itself — slow handlers directly slow the transfer.
//! - **Not panic.** Panics propagate through the tokio runtime and can abort the operation.
//! - **Be idempotent / tolerant of redundant state.** The library guarantees event *ordering* but not *deduplication*;
//!   e.g., a file may receive multiple `FileStatus::Complete` events across `Progress` and a final cleanup emit in edge
//!   cases. Consumers that track completion should use a set keyed by filename to ignore repeats.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Receives progress updates from long-running upload and download operations.
///
/// Register a handler by wrapping it in [`Progress`] and passing it to the
/// `.progress(...)` setter of any method builder that supports progress reporting.
/// See the [module-level docs](self) for the event model, ordering guarantees, and
/// the must-not-block / `Send + Sync` contract.
///
/// # Example
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// use hf_hub::progress::{ProgressEvent, ProgressHandler, UploadEvent};
///
/// struct ByteCounter {
///     bytes: AtomicU64,
/// }
///
/// impl ProgressHandler for ByteCounter {
///     fn on_progress(&self, event: &ProgressEvent) {
///         if let ProgressEvent::Upload(UploadEvent::Progress {
///             bytes_completed, ..
///         }) = event
///         {
///             self.bytes.store(*bytes_completed, Ordering::Relaxed);
///         }
///     }
/// }
/// ```
pub trait ProgressHandler: Send + Sync {
    /// Invoked by the library for each progress event. The `event` reference is
    /// only valid for the duration of the call.
    ///
    /// Called from async tasks, sometimes while a lock that keeps events ordered is
    /// held: return quickly and never block. Hand slow work such as terminal I/O to
    /// another thread.
    fn on_progress(&self, event: &ProgressEvent);
}

/// Shared-ownership wrapper around a [`ProgressHandler`] trait object.
///
/// Internally an `Arc<dyn ProgressHandler>`, so cloning is cheap. `progress` setters
/// take `impl Into<Progress>`, so an owned handler, an `Arc<H>`, or an
/// `Arc<dyn ProgressHandler>` can be passed directly.
///
/// ```
/// use std::sync::Arc;
///
/// use hf_hub::progress::{Progress, ProgressEvent, ProgressHandler};
///
/// struct Noop;
/// impl ProgressHandler for Noop {
///     fn on_progress(&self, _event: &ProgressEvent) {}
/// }
///
/// let handler: Progress = Noop.into();
/// let shared: Progress = Arc::new(Noop).into();
/// let direct = Progress::new(Noop);
/// ```
pub struct Progress(Arc<dyn ProgressHandler>);

impl Progress {
    /// Wrap a handler value in a new `Progress`.
    pub fn new<H: ProgressHandler + 'static>(handler: H) -> Self {
        Self(Arc::new(handler))
    }
}

impl Clone for Progress {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl std::fmt::Debug for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Progress").finish_non_exhaustive()
    }
}

impl std::ops::Deref for Progress {
    type Target = dyn ProgressHandler;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl<H: ProgressHandler + 'static> From<H> for Progress {
    fn from(handler: H) -> Self {
        Self(Arc::new(handler))
    }
}

impl<H: ProgressHandler + 'static> From<Arc<H>> for Progress {
    fn from(handler: Arc<H>) -> Self {
        Self(handler)
    }
}

impl From<Arc<dyn ProgressHandler>> for Progress {
    fn from(handler: Arc<dyn ProgressHandler>) -> Self {
        Self(handler)
    }
}

/// Top-level progress event dispatched to [`ProgressHandler::on_progress`].
///
/// A single operation emits only one variant family — uploads never produce
/// `Download(*)` and vice versa.
#[derive(Debug, Clone)]
pub enum ProgressEvent {
    /// Emitted by upload operations (`upload_file`, `upload_folder`, `create_commit`,
    /// `HFBucket::upload_files`, bucket sync in the upload direction).
    Upload(UploadEvent),
    /// Emitted by download operations (`download_file`, `snapshot_download`,
    /// `HFBucket::download_files`, bucket sync in the download direction).
    Download(DownloadEvent),
}

/// Lifecycle events for a single upload operation. See the [module-level
/// docs](self) for the `Start` → `Progress` → `Committing` → `Complete` ordering and
/// the silent-gap caveats.
///
/// `#[non_exhaustive]`: matches must include a wildcard arm so new events can be added without a
/// SemVer break.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum UploadEvent {
    /// Upload has begun. For `upload_folder`, operations are discovered
    /// incrementally, so both totals are `0` here and `Progress::total_bytes` grows instead.
    Start {
        /// Number of files the operation will upload (excludes deletes and other
        /// non-add operations in a commit).
        total_files: usize,
        /// Sum of source-content sizes in bytes, before xet deduplication.
        total_bytes: u64,
    },

    /// Byte-level progress during the active upload phase, emitted at ~10Hz by the
    /// xet upload poll loop.
    ///
    /// Two byte-count dimensions are reported because xet performs content-defined
    /// deduplication. The `bytes_completed` / `total_bytes` pair tracks logical
    /// content bytes (use for a "% processed" bar); the `transfer_bytes_*` triplet
    /// tracks post-dedup network bytes actually sent (use for a "network activity"
    /// bar). For deduplicated data, `transfer_bytes` ≪ `total_bytes`.
    ///
    /// `files` is a snapshot of every xet-tracked file's state at this event. May
    /// be empty for operations that don't go through xet (small inline files skip
    /// `Progress` entirely).
    Progress {
        /// Logical content bytes processed so far across all files.
        bytes_completed: u64,
        /// Total logical content bytes for the operation (matches `Start.total_bytes`, except for
        /// `upload_folder`, where it grows as operations are discovered).
        total_bytes: u64,
        /// Rate of logical content processing in bytes/sec. `None` during warm-up.
        bytes_per_sec: Option<f64>,
        /// Post-dedup network bytes actually sent so far.
        transfer_bytes_completed: u64,
        /// Total post-dedup network bytes the operation is expected to send.
        transfer_bytes: u64,
        /// Rate of network transfer in bytes/sec. `None` during warm-up.
        transfer_bytes_per_sec: Option<f64>,
        /// Per-file snapshot of every xet-tracked file in the upload.
        files: Vec<FileProgress>,
    },

    /// Emitted once, immediately before the commit API call. Signals that all byte
    /// transfer is done; the call itself is silent until `Complete`. For a multi-commit
    /// `upload_folder`, emitted once: before the final batch is committed
    /// when the end of the input is already known, otherwise after the last
    /// [`CommitCompleted`](Self::CommitCompleted).
    Committing,

    /// Emitted by `upload_folder` with `create_pr` once the pull request is
    /// opened, before anything is committed to it. If the upload later fails, the pull request stays
    /// open with the commits that landed; resume into it with `revision = "refs/pr/{pr_num}"`.
    PullRequestOpened {
        /// Number of the opened pull request.
        pr_num: u64,
        /// URL of the opened pull request.
        pr_url: String,
    },

    /// Emitted by `upload_folder` after each of its commits lands, including the final one.
    /// Large folders are uploaded as several commits; this reports each as it completes.
    CommitCompleted {
        /// 0-based index of the commit that just landed.
        commit_index: usize,
        /// SHA of the landed commit, when the API returned one.
        commit_oid: Option<String>,
    },

    /// Emitted by `upload_folder` when files are left out of the upload: `unchanged` files
    /// already match the remote content, `ignored` files are excluded by the repository's `.gitignore` rules.
    /// Counts are per event; sum them for the upload's totals.
    FilesSkipped {
        /// Files whose content matches the remote one.
        unchanged: usize,
        /// Files the Hub ignores.
        ignored: usize,
    },

    /// Terminal event on success. Not emitted on failure — check the returned `Result`.
    Complete,
}

/// Lifecycle events for a single download operation. See the [module-level
/// docs](self) for ordering, the per-file `Progress` vs batch `AggregateProgress`
/// model, and cache-hit fast paths.
#[derive(Debug, Clone)]
pub enum DownloadEvent {
    /// Download operation has begun; totals are known. Fires after the HEAD round-trip
    /// (or HEAD fan-out for `snapshot_download`).
    Start {
        /// Number of files to download.
        total_files: usize,
        /// Sum of remote file sizes in bytes, as reported by HEAD responses.
        total_bytes: u64,
    },

    /// Per-file progress **delta** — `files` contains only files whose status or
    /// byte count changed since the previous `Progress` event. Consumers wanting a
    /// running view of every file must accumulate state by filename.
    Progress {
        /// Files whose state changed since the previous `Progress` event.
        files: Vec<FileProgress>,
    },

    /// Aggregate progress for the in-flight download (~10Hz for xet batches).
    ///
    /// Logical bytes measure file reconstruction/content; transfer bytes measure network
    /// activity and can advance before any reconstructed bytes are reported.
    /// Compression, caching and deduplication mean the two dimensions can differ.
    /// Transfer totals are discovered during reconstruction and can grow, so they
    /// must not be used as a fixed file size or as a file-completion signal.
    AggregateProgress {
        /// Logical file bytes reconstructed so far across the in-flight xet batch.
        bytes_completed: u64,
        /// Total logical file bytes for the in-flight xet batch.
        total_bytes: u64,
        /// Reconstruction rate in bytes/sec. `None` until enough samples accumulate.
        bytes_per_sec: Option<f64>,
        /// Bytes fetched so far from the network or xet's chunk cache.
        ///
        /// For plain HTTP downloads this equals `bytes_completed`; for xet it can lead
        /// reconstruction and can differ due to compression, caching and deduplication.
        transfer_bytes_completed: u64,
        /// Fetch bytes discovered so far. For xet this grows as reconstruction proceeds, so it
        /// is not a stable total: for display, prefer `transfer_bytes_completed` and the rate
        /// without a denominator.
        transfer_bytes: u64,
        /// Network transfer rate in bytes/sec. `None` until enough samples accumulate.
        transfer_bytes_per_sec: Option<f64>,
    },

    /// Terminal event on success. Not emitted on failure — check the returned `Result`.
    Complete,
}

/// Progress for a single file, carried in `Progress` events. See the parent
/// variant's docs for whether `files` is a snapshot ([`UploadEvent::Progress`]) or
/// a delta ([`DownloadEvent::Progress`]).
#[derive(Debug, Clone)]
pub struct FileProgress {
    /// Path as known by the repository or bucket (the `path_in_repo` used when
    /// uploading, or the remote path as returned from tree listing).
    pub filename: String,
    /// Logical content bytes completed for this file. For Xet downloads this is
    /// reconstructed data, not network bytes; see [`DownloadEvent::AggregateProgress`].
    pub bytes_completed: u64,
    /// Total bytes expected for this file. Zero when the size is unknown (e.g.,
    /// fast-path cached files emitted purely to signal completion).
    pub total_bytes: u64,
    /// Current lifecycle stage.
    pub status: FileStatus,
}

/// Lifecycle stage of an individual file within a transfer: `Started` →
/// `InProgress` → `Complete`. Not every stage is observed for every file (fast
/// transfers may skip from `Started` to `Complete`, cache hits emit only `Complete`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileStatus {
    /// File has been queued for transfer but no bytes have moved yet.
    Started,
    /// Bytes are actively being transferred.
    InProgress,
    /// All bytes for this file have been transferred. Terminal state.
    Complete,
}

impl From<UploadEvent> for ProgressEvent {
    fn from(event: UploadEvent) -> Self {
        ProgressEvent::Upload(event)
    }
}

impl From<DownloadEvent> for ProgressEvent {
    fn from(event: DownloadEvent) -> Self {
        ProgressEvent::Download(event)
    }
}

pub(crate) trait EmitEvent {
    fn emit(&self, event: impl Into<ProgressEvent>);
}

impl<T: ProgressHandler + ?Sized> EmitEvent for T {
    fn emit(&self, event: impl Into<ProgressEvent>) {
        self.on_progress(&event.into());
    }
}

impl EmitEvent for Option<Progress> {
    fn emit(&self, event: impl Into<ProgressEvent>) {
        if let Some(h) = self {
            h.on_progress(&event.into());
        }
    }
}

/// Shared state for a download operation's aggregate byte counters.
///
/// Xet batches and HTTP downloads both update it, so mixed snapshots expose one
/// combined `AggregateProgress` stream. Logical bytes count reconstructed file
/// content; transfer bytes count network/cache fetches. Xet's transfer totals
/// are discovered during reconstruction, so they are not a stable denominator.
#[derive(Clone)]
pub(crate) struct DownloadProgress {
    inner: Arc<DownloadProgressInner>,
}

struct DownloadProgressInner {
    handler: Option<Progress>,
    xet_bytes_completed: AtomicU64,
    xet_total_bytes: AtomicU64,
    xet_transfer_bytes_completed: AtomicU64,
    xet_transfer_bytes: AtomicU64,
    http_bytes_completed: AtomicU64,
    http_total_bytes: AtomicU64,
    http_transfer_bytes_completed: AtomicU64,
    http_transfer_bytes: AtomicU64,
    http_active: std::sync::atomic::AtomicBool,
    bytes_per_sec: AtomicU64,
    transfer_bytes_per_sec: AtomicU64,
    rate_state: std::sync::Mutex<HttpRateState>,
}

struct HttpRateState {
    last_bytes_completed: u64,
    last_transfer_bytes_completed: u64,
    #[cfg(not(target_family = "wasm"))]
    last_emit: Option<std::time::Instant>,
}

impl DownloadProgress {
    pub(crate) fn new(handler: &Option<Progress>) -> Self {
        Self {
            inner: Arc::new(DownloadProgressInner {
                handler: handler.clone(),
                xet_bytes_completed: AtomicU64::new(0),
                xet_total_bytes: AtomicU64::new(0),
                xet_transfer_bytes_completed: AtomicU64::new(0),
                xet_transfer_bytes: AtomicU64::new(0),
                http_bytes_completed: AtomicU64::new(0),
                http_total_bytes: AtomicU64::new(0),
                http_transfer_bytes_completed: AtomicU64::new(0),
                http_transfer_bytes: AtomicU64::new(0),
                http_active: std::sync::atomic::AtomicBool::new(false),
                bytes_per_sec: AtomicU64::new(f64::NAN.to_bits()),
                transfer_bytes_per_sec: AtomicU64::new(f64::NAN.to_bits()),
                rate_state: std::sync::Mutex::new(HttpRateState {
                    last_bytes_completed: 0,
                    last_transfer_bytes_completed: 0,
                    #[cfg(not(target_family = "wasm"))]
                    last_emit: None,
                }),
            }),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.inner.handler.is_some()
    }

    /// Adds to the logical total, returning a handle for advancing completed bytes.
    pub(crate) fn add_expected(&self, total_bytes: u64) -> DownloadProgressFile {
        self.inner.http_active.store(true, Ordering::Relaxed);
        self.inner.http_total_bytes.fetch_add(total_bytes, Ordering::Relaxed);
        self.track_file(0)
    }

    pub(crate) fn track_file(&self, completed: u64) -> DownloadProgressFile {
        DownloadProgressFile {
            inner: Arc::new(std::sync::Mutex::new(DownloadProgressFileInner {
                progress: self.clone(),
                completed,
                started: false,
            })),
        }
    }

    pub(crate) fn set_xet_report(
        &self,
        bytes_completed: u64,
        total_bytes: u64,
        bytes_per_sec: Option<f64>,
        transfer_bytes_completed: u64,
        transfer_bytes: u64,
        transfer_bytes_per_sec: Option<f64>,
    ) {
        self.inner.xet_bytes_completed.store(bytes_completed, Ordering::Relaxed);
        self.inner.xet_total_bytes.store(total_bytes, Ordering::Relaxed);
        self.inner
            .xet_transfer_bytes_completed
            .store(transfer_bytes_completed, Ordering::Relaxed);
        self.inner.xet_transfer_bytes.store(transfer_bytes, Ordering::Relaxed);
        self.inner
            .bytes_per_sec
            .store(bytes_per_sec.map_or(f64::NAN.to_bits(), f64::to_bits), Ordering::Relaxed);
        self.inner
            .transfer_bytes_per_sec
            .store(transfer_bytes_per_sec.map_or(f64::NAN.to_bits(), f64::to_bits), Ordering::Relaxed);
    }

    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) fn snapshot(&self) -> (u64, u64, u64, u64, Option<f64>, Option<f64>) {
        fn optional_rate(bits: u64) -> Option<f64> {
            let rate = f64::from_bits(bits);
            (!rate.is_nan()).then_some(rate)
        }

        (
            self.inner.xet_bytes_completed.load(Ordering::Relaxed)
                + self.inner.http_bytes_completed.load(Ordering::Relaxed),
            self.inner.xet_total_bytes.load(Ordering::Relaxed) + self.inner.http_total_bytes.load(Ordering::Relaxed),
            self.inner.xet_transfer_bytes_completed.load(Ordering::Relaxed)
                + self.inner.http_transfer_bytes_completed.load(Ordering::Relaxed),
            self.inner.xet_transfer_bytes.load(Ordering::Relaxed)
                + self.inner.http_transfer_bytes.load(Ordering::Relaxed),
            optional_rate(self.inner.bytes_per_sec.load(Ordering::Relaxed)),
            optional_rate(self.inner.transfer_bytes_per_sec.load(Ordering::Relaxed)),
        )
    }

    fn http_rates(&self, bytes_completed: u64, transfer_bytes_completed: u64) -> (Option<f64>, Option<f64>) {
        #[cfg(target_family = "wasm")]
        {
            let _ = (bytes_completed, transfer_bytes_completed);
            return (None, None);
        }
        #[cfg(not(target_family = "wasm"))]
        {
            if !self.inner.http_active.load(Ordering::Relaxed) {
                return (None, None);
            }
            let mut state = self.inner.rate_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let now = std::time::Instant::now();
            let Some(last_emit) = state.last_emit else {
                state.last_bytes_completed = bytes_completed;
                state.last_transfer_bytes_completed = transfer_bytes_completed;
                state.last_emit = Some(now);
                return (None, None);
            };
            let elapsed = now.duration_since(last_emit).as_secs_f64();
            if elapsed <= 0.0 {
                return (None, None);
            }
            if bytes_completed < state.last_bytes_completed
                || transfer_bytes_completed < state.last_transfer_bytes_completed
            {
                state.last_bytes_completed = bytes_completed;
                state.last_transfer_bytes_completed = transfer_bytes_completed;
                state.last_emit = Some(now);
                return (None, None);
            }
            let bytes_rate = (bytes_completed - state.last_bytes_completed) as f64 / elapsed;
            let transfer_rate =
                (transfer_bytes_completed.saturating_sub(state.last_transfer_bytes_completed)) as f64 / elapsed;
            state.last_bytes_completed = bytes_completed;
            state.last_transfer_bytes_completed = transfer_bytes_completed;
            state.last_emit = Some(now);
            (Some(bytes_rate), Some(transfer_rate))
        }
    }

    pub(crate) fn emit_progress(&self, files: Vec<FileProgress>) {
        self.inner.handler.emit(DownloadEvent::Progress { files });
    }

    pub(crate) fn emit(&self) {
        fn optional_rate(bits: u64) -> Option<f64> {
            let rate = f64::from_bits(bits);
            (!rate.is_nan()).then_some(rate)
        }

        let xet_completed = self.inner.xet_bytes_completed.load(Ordering::Relaxed);
        let xet_total = self.inner.xet_total_bytes.load(Ordering::Relaxed);
        let xet_transfer_completed = self.inner.xet_transfer_bytes_completed.load(Ordering::Relaxed);
        let xet_transfer = self.inner.xet_transfer_bytes.load(Ordering::Relaxed);
        let http_completed = self.inner.http_bytes_completed.load(Ordering::Relaxed);
        let http_total = self.inner.http_total_bytes.load(Ordering::Relaxed);
        let http_transfer_completed = self.inner.http_transfer_bytes_completed.load(Ordering::Relaxed);
        let http_transfer = self.inner.http_transfer_bytes.load(Ordering::Relaxed);
        let (http_bytes_per_sec, http_transfer_bytes_per_sec) =
            self.http_rates(http_completed, http_transfer_completed);
        let bytes_per_sec =
            add_rates(optional_rate(self.inner.bytes_per_sec.load(Ordering::Relaxed)), http_bytes_per_sec);
        let transfer_bytes_per_sec = add_rates(
            optional_rate(self.inner.transfer_bytes_per_sec.load(Ordering::Relaxed)),
            http_transfer_bytes_per_sec,
        );
        self.inner.handler.emit(DownloadEvent::AggregateProgress {
            bytes_completed: xet_completed + http_completed,
            total_bytes: xet_total + http_total,
            bytes_per_sec,
            transfer_bytes_completed: xet_transfer_completed + http_transfer_completed,
            transfer_bytes: xet_transfer + http_transfer,
            transfer_bytes_per_sec,
        });
    }
}

fn add_rates(left: Option<f64>, right: Option<f64>) -> Option<f64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left + right),
        (Some(rate), None) | (None, Some(rate)) => Some(rate),
        (None, None) => None,
    }
}

#[derive(Clone)]
pub(crate) struct DownloadProgressFile {
    inner: Arc<std::sync::Mutex<DownloadProgressFileInner>>,
}

struct DownloadProgressFileInner {
    progress: DownloadProgress,
    completed: u64,
    started: bool,
}

impl DownloadProgressFile {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, DownloadProgressFileInner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn emit(&self) {
        let progress = self.lock_inner().progress.clone();
        progress.emit();
    }

    pub(crate) fn is_started(&self) -> bool {
        self.lock_inner().started
    }

    pub(crate) fn mark_started(&self) {
        self.lock_inner().started = true;
    }

    pub(crate) fn advance(&self, bytes_completed: u64) {
        let mut state = self.lock_inner();
        let previous = state.completed;
        state.completed = bytes_completed;
        let progress = state.progress.clone();
        drop(state);

        let (completed, transfer_completed) =
            &(&progress.inner.http_bytes_completed, &progress.inner.http_transfer_bytes_completed);
        if bytes_completed >= previous {
            let delta = bytes_completed - previous;
            completed.fetch_add(delta, Ordering::Relaxed);
            transfer_completed.fetch_add(delta, Ordering::Relaxed);
        } else {
            let delta = previous - bytes_completed;
            completed.fetch_sub(delta, Ordering::Relaxed);
            transfer_completed.fetch_sub(delta, Ordering::Relaxed);
        }
        let transfer_total = transfer_completed.load(Ordering::Relaxed);
        progress.inner.http_transfer_bytes.store(transfer_total, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    struct RecordingHandler {
        events: Mutex<Vec<ProgressEvent>>,
    }

    impl RecordingHandler {
        fn new() -> Self {
            Self {
                events: Mutex::new(Vec::new()),
            }
        }

        fn events(&self) -> Vec<ProgressEvent> {
            self.events.lock().unwrap().clone()
        }
    }

    impl ProgressHandler for RecordingHandler {
        fn on_progress(&self, event: &ProgressEvent) {
            self.events.lock().unwrap().push(event.clone());
        }
    }

    #[test]
    fn handler_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Arc<RecordingHandler>>();
    }

    #[test]
    fn emit_with_none_is_noop() {
        let progress: Option<Progress> = None;
        progress.emit(DownloadEvent::Complete);
    }

    #[test]
    fn emit_records_events() {
        let handler = Arc::new(RecordingHandler::new());
        let progress: Option<Progress> = Some(handler.clone().into());

        progress.emit(UploadEvent::Start {
            total_files: 2,
            total_bytes: 1024,
        });
        progress.emit(UploadEvent::Progress {
            bytes_completed: 512,
            total_bytes: 1024,
            bytes_per_sec: Some(100.0),
            transfer_bytes_completed: 0,
            transfer_bytes: 0,
            transfer_bytes_per_sec: None,
            files: vec![],
        });
        progress.emit(UploadEvent::Complete);

        let events = handler.events();
        assert_eq!(events.len(), 3);
        assert!(matches!(events[0], ProgressEvent::Upload(UploadEvent::Start { .. })));
        assert!(matches!(events[1], ProgressEvent::Upload(UploadEvent::Progress { .. })));
        assert!(matches!(events[2], ProgressEvent::Upload(UploadEvent::Complete)));
    }

    #[test]
    fn download_file_lifecycle() {
        let handler = Arc::new(RecordingHandler::new());
        let progress: Option<Progress> = Some(handler.clone().into());

        progress.emit(DownloadEvent::Start {
            total_files: 1,
            total_bytes: 1000,
        });
        progress.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "file.bin".to_string(),
                bytes_completed: 0,
                total_bytes: 1000,
                status: FileStatus::Started,
            }],
        });
        progress.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "file.bin".to_string(),
                bytes_completed: 500,
                total_bytes: 1000,
                status: FileStatus::InProgress,
            }],
        });
        progress.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "file.bin".to_string(),
                bytes_completed: 1000,
                total_bytes: 1000,
                status: FileStatus::Complete,
            }],
        });
        progress.emit(DownloadEvent::Complete);

        let events = handler.events();
        assert_eq!(events.len(), 5);
    }

    #[test]
    fn upload_event_ordering() {
        let handler = Arc::new(RecordingHandler::new());
        let progress: Option<Progress> = Some(handler.clone().into());

        progress.emit(UploadEvent::Start {
            total_files: 1,
            total_bytes: 100,
        });
        progress.emit(UploadEvent::Progress {
            bytes_completed: 50,
            total_bytes: 100,
            bytes_per_sec: None,
            transfer_bytes_completed: 0,
            transfer_bytes: 0,
            transfer_bytes_per_sec: None,
            files: vec![],
        });
        progress.emit(UploadEvent::Committing);
        progress.emit(UploadEvent::Complete);

        let events = handler.events();
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], ProgressEvent::Upload(UploadEvent::Start { .. })));
        assert!(matches!(events[1], ProgressEvent::Upload(UploadEvent::Progress { .. })));
        assert!(matches!(events[2], ProgressEvent::Upload(UploadEvent::Committing)));
        assert!(matches!(events[3], ProgressEvent::Upload(UploadEvent::Complete)));
    }

    #[test]
    fn upload_progress_with_per_file_data() {
        let handler = Arc::new(RecordingHandler::new());
        let progress: Option<Progress> = Some(handler.clone().into());

        progress.emit(UploadEvent::Progress {
            bytes_completed: 500,
            total_bytes: 1000,
            bytes_per_sec: Some(100.0),
            transfer_bytes_completed: 250,
            transfer_bytes: 800,
            transfer_bytes_per_sec: Some(50.0),
            files: vec![
                FileProgress {
                    filename: "model/weights.bin".to_string(),
                    bytes_completed: 300,
                    total_bytes: 600,
                    status: FileStatus::InProgress,
                },
                FileProgress {
                    filename: "config.json".to_string(),
                    bytes_completed: 200,
                    total_bytes: 400,
                    status: FileStatus::InProgress,
                },
            ],
        });

        let events = handler.events();
        assert_eq!(events.len(), 1);
        if let ProgressEvent::Upload(UploadEvent::Progress {
            files,
            transfer_bytes_completed,
            transfer_bytes,
            transfer_bytes_per_sec,
            ..
        }) = &events[0]
        {
            assert_eq!(files.len(), 2);
            assert_eq!(files[0].filename, "model/weights.bin");
            assert_eq!(files[1].filename, "config.json");
            assert_eq!(*transfer_bytes_completed, 250);
            assert_eq!(*transfer_bytes, 800);
            assert_eq!(*transfer_bytes_per_sec, Some(50.0));
        } else {
            panic!("expected Upload(Progress)");
        }
    }
}
