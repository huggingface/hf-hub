//! Repository file and snapshot download builders.
//!
//! Builders on [`HFRepository`] for fetching file contents:
//!
//! - [`HFRepository::download_file`] — download one file to the cache or a local directory.
//! - [`HFRepository::download_file_stream`] — stream a file (or byte range) without buffering.
//! - [`HFRepository::download_file_to_bytes`] — read a file (or byte range) into memory.
//! - [`HFRepository::snapshot_download`] — download all files at a revision, optionally filtered by allow/ignore globs
//!   matched against repo-relative paths.
//!
//! Range parameters use Rust `std::ops::Range<u64>` semantics (start-inclusive, end-exclusive).
//! See each builder's docs for the exact path / range / glob format rules.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
#[cfg(not(target_family = "wasm"))]
use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use bon::bon;
#[cfg(not(target_family = "wasm"))]
use futures::TryStreamExt;
use futures::stream::{Stream, StreamExt};
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
#[cfg(not(target_family = "wasm"))]
use reqwest::header::IF_NONE_MATCH;
#[cfg(not(target_family = "wasm"))]
use serde::Deserialize;

use super::files::{extract_file_size, missing_xet_file_size_error};
#[cfg(not(target_family = "wasm"))]
use super::{
    FileMetadataInfo,
    files::{extract_commit_hash, extract_etag, extract_xet_file_size, extract_xet_hash, matches_any_glob},
};
use super::{HFRepository, RepoTreeEntry, RepoType};
#[cfg(not(target_family = "wasm"))]
use crate::cache::storage as cache;
use crate::error::{HFError, HFResult};
use crate::progress::{DownloadEvent, DownloadProgress, EmitEvent, FileProgress, FileStatus, Progress};
use crate::{constants, retry};

/// Boxed byte stream returned by [`HFRepository::download_file_stream`].
///
/// `Send + Unpin` on native targets; on wasm the browser `reqwest` backend
/// produces `!Send` streams, so the `Send` bound is dropped.
#[cfg(not(target_family = "wasm"))]
pub type HFByteStream = Box<dyn Stream<Item = HFResult<bytes::Bytes>> + Send + Unpin>;
#[cfg(target_family = "wasm")]
pub type HFByteStream = Box<dyn Stream<Item = HFResult<bytes::Bytes>> + Unpin>;

/// Internal options struct used by the file download helpers.
#[cfg(not(target_family = "wasm"))]
struct DownloadFileParams {
    filename: String,
    local_dir: Option<PathBuf>,
    revision: Option<String>,
    force_download: bool,
    local_files_only: bool,
    progress: Option<Progress>,
    download_progress: DownloadProgress,
    emit_start: bool,
}

/// Where a download's bytes come from, resolved once per download.
enum DownloadSource {
    Xet {
        content_length: Option<u64>,
        stream: HFByteStream,
    },
    Http {
        url: String,
    },
}

/// Internal options struct used by the streaming download helpers.
struct DownloadFileStreamParams {
    filename: String,
    revision: Option<String>,
    range: Option<std::ops::Range<u64>>,
    progress: Option<Progress>,
}

#[cfg(not(target_family = "wasm"))]
struct CachedFileTarget<'a> {
    cache_dir: &'a Path,
    repo_folder: &'a str,
    revision: &'a str,
    commit_hash: &'a str,
    filename: &'a str,
    etag: &'a str,
}

/// Internal options struct used by `snapshot_download_impl`.
#[cfg(not(target_family = "wasm"))]
struct SnapshotDownloadParams {
    revision: Option<String>,
    allow_patterns: Option<Vec<String>>,
    ignore_patterns: Option<Vec<String>>,
    local_dir: Option<PathBuf>,
    force_download: bool,
    local_files_only: bool,
    max_workers: Option<usize>,
    progress: Option<Progress>,
}

/// Reject a repo file path that would resolve outside the directory it is joined onto.
///
/// Download destinations are built with `dir.join(filename)`, where `dir` is the caller's
/// `local_dir` or the cache snapshot folder and `filename` comes from the caller or from the
/// repo's file listing. `Path::join` follows `..` and replaces the base entirely when given an
/// absolute, root-relative, drive or UNC path. Same rules as the Python client's
/// `_validate_relative_filename`, applied under both POSIX and Windows path rules on every
/// platform, so a tree written on Linux is still safe to read on Windows.
#[cfg(not(target_family = "wasm"))]
fn ensure_relative_repo_path(filename: &str) -> Result<(), String> {
    let normalized = filename.replace('\\', "/");
    if normalized.split('/').any(|segment| segment == "..") {
        return Err(format!("file path {filename:?} must not contain a '..' segment"));
    }
    let anchored = filename.starts_with(['/', '\\'])
        || filename
            .split('/')
            .any(|part| part.starts_with('\\') || part.chars().nth(1) == Some(':'));
    if anchored {
        return Err(format!(
            "file path {filename:?} must be relative to the repository root (no absolute, drive or UNC path)"
        ));
    }
    if normalized.split('/').all(|segment| segment.is_empty() || segment == ".") {
        return Err(format!("file path {filename:?} does not name a file"));
    }
    Ok(())
}

impl<T: RepoType> HFRepository<T> {
    #[cfg(not(target_family = "wasm"))]
    async fn download_file_impl(&self, params: DownloadFileParams) -> HFResult<PathBuf> {
        let result = self.download_file_inner(&params).await;
        if result.is_ok() {
            params.progress.emit(DownloadEvent::Complete);
        }
        result
    }

    #[cfg(not(target_family = "wasm"))]
    async fn download_file_inner(&self, params: &DownloadFileParams) -> HFResult<PathBuf> {
        ensure_relative_repo_path(&params.filename).map_err(HFError::InvalidParameter)?;
        if let Some(local_dir) = &params.local_dir {
            if params.local_files_only {
                let dest_path = local_dir.join(&params.filename);
                return if dest_path.is_file() {
                    Ok(dest_path)
                } else {
                    Err(HFError::LocalEntryNotFound {
                        path: params.filename.clone(),
                    })
                };
            }
            self.download_file_to_local_dir(params).await
        } else {
            if !self.hf_client.cache_enabled() {
                return Err(HFError::CacheNotEnabled);
            }
            self.download_file_to_cache(params).await
        }
    }

    // Determine whether the file is xet-backed and learn its size.
    //
    // Native: HEAD the resolve URL and read `X-Xet-Hash` /
    // `Content-Length` / `X-Linked-Size` from the response headers. Stop at the
    // first absolute redirect: the Hub sets those headers on the 302 itself and
    // the CDN response it points at has none of them.
    //
    // Wasm: the resolve URL 302-redirects to a CAS blob URL, and the Fetch
    // spec only surfaces the final response's headers when following
    // redirects (`redirect: 'manual'` doesn't help — it yields an opaque
    // response with no readable headers). So on wasm we dispatch via
    // `paths-info`, a non-redirecting JSON endpoint that returns the same
    // metadata in the body.
    #[cfg(not(target_family = "wasm"))]
    async fn resolve_xet_hash_and_size(
        &self,
        revision: &str,
        filename: &str,
    ) -> HFResult<(Option<String>, Option<u64>)> {
        let repo_path = self.repo_path();
        let url = self
            .hf_client
            .download_url(self.repo_type.url_prefix(), &repo_path, revision, filename)?;
        let headers = self.hf_client.auth_headers();
        let head_response = self.hf_client.head_with_relative_redirects(&url, &headers).await?;
        let head_response = if head_response.status().is_redirection() {
            head_response
        } else {
            self.hf_client
                .check_response(
                    head_response,
                    Some(&repo_path),
                    crate::error::NotFoundContext::Entry {
                        path: filename.to_string(),
                    },
                )
                .await?
        };
        Ok((extract_xet_hash(&head_response), extract_file_size(&head_response)))
    }

    #[cfg(target_family = "wasm")]
    async fn resolve_xet_hash_and_size(
        &self,
        revision: &str,
        filename: &str,
    ) -> HFResult<(Option<String>, Option<u64>)> {
        let entries = self
            .get_paths_info()
            .paths(vec![filename.to_string()])
            .revision(revision.to_string())
            .send()
            .await?;
        let entry = entries
            .into_iter()
            .find(|e| matches!(e, RepoTreeEntry::File { path, .. } if path == filename));
        match entry {
            Some(RepoTreeEntry::File { xet_hash, size, .. }) => Ok((xet_hash, Some(size))),
            _ => Err(HFError::EntryNotFound {
                path: filename.to_string(),
                repo_id: self.repo_path(),
                context: None,
            }),
        }
    }

    /// Validates the request and resolves where the file's bytes come from, opening the xet stream
    /// for xet-backed files.
    async fn resolve_download_source(&self, params: &DownloadFileStreamParams) -> HFResult<DownloadSource> {
        if let Some(ref range) = params.range
            && range.start >= range.end
        {
            return Err(HFError::InvalidParameter(format!(
                "range start ({}) must be less than end ({})",
                range.start, range.end
            )));
        }

        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let url =
            self.hf_client
                .download_url(self.repo_type.url_prefix(), &self.repo_path(), revision, &params.filename)?;

        let (xet_hash, file_size_hint) = self.resolve_xet_hash_and_size(revision, &params.filename).await?;

        let Some(xet_hash) = xet_hash else {
            return Ok(DownloadSource::Http { url });
        };
        let file_size = file_size_hint.ok_or_else(|| missing_xet_file_size_error(&params.filename, url.clone()))?;
        let content_length = params.range.as_ref().map(|r| r.end.saturating_sub(r.start)).or(Some(file_size));
        let stream = self
            .xet_download_stream(revision, &xet_hash, file_size, params.range.clone())
            .await?;
        Ok(DownloadSource::Xet {
            content_length,
            stream: Box::new(Box::pin(stream)),
        })
    }

    /// GETs the bytes of `url` (within `range`, when set) that come after the first `resume_from`.
    /// Returns the response and the offset its body starts at, which is 0 when the server ignored
    /// the `Range` header and sent everything.
    async fn resumed_get(
        &self,
        url: &str,
        headers: &HeaderMap,
        filename: &str,
        range: Option<&Range<u64>>,
        resume_from: u64,
    ) -> HFResult<(reqwest::Response, u64)> {
        let range_header = resume_range_header(range, resume_from);
        let response = retry::retry(self.hf_client.retry_config(), || {
            let mut req = self.hf_client.http_client().get(url).headers(headers.clone());
            if let Some(ref range) = range_header {
                req = req.header(reqwest::header::RANGE, range);
            }
            req.send()
        })
        .await?;
        let response = self
            .hf_client
            .check_response(
                response,
                Some(&self.repo_path()),
                crate::error::NotFoundContext::Entry {
                    path: filename.to_string(),
                },
            )
            .await?;
        if resume_from > 0 && response.status() == StatusCode::OK {
            tracing::warn!(url, resume_from, "server ignored the Range header, downloading from the start");
            return Ok((response, 0));
        }
        Ok((response, resume_from))
    }

    /// Downloads `url` into `dest`, resuming from the bytes already written when the body is cut
    /// off mid-transfer, then checks the file is `expected_size` bytes long when that is known.
    #[cfg(not(target_family = "wasm"))]
    async fn http_download_to_file(
        &self,
        url: &str,
        dest: &Path,
        filename: &str,
        expected_size: Option<u64>,
        progress: &Option<Progress>,
        download_progress: &DownloadProgress,
    ) -> HFResult<()> {
        let headers = self.hf_client.auth_headers();
        let file_size = expected_size.unwrap_or(0);
        let _ = download_progress.add_expected(file_size);
        let bytes_written = AtomicU64::new(0);
        let file_progress = download_progress.track_file(0);
        retry::resume_on_body_error(self.hf_client.retry_config(), &bytes_written, || async {
            let resume_from = bytes_written.load(Ordering::Relaxed);
            if resume_from > 0 && Some(resume_from) == expected_size {
                return Ok(());
            }
            let (response, offset) = self.resumed_get(url, &headers, filename, None, resume_from).await?;
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(dest)?;
            file.set_len(offset)?;
            file.seek(SeekFrom::Start(offset))?;
            bytes_written.store(offset, Ordering::Relaxed);
            let file_progress = file_progress.clone();
            stream_response_to_file_with_progress(
                response,
                file,
                progress,
                filename,
                file_size,
                &bytes_written,
                &file_progress,
            )
            .await
        })
        .await?;
        check_downloaded_size(filename, expected_size, bytes_written.load(Ordering::Relaxed))
    }

    /// Streams the body of `response`, resuming with a ranged GET from the next unread byte when
    /// it is cut off mid-transfer, then checks the stream was `expected_size` bytes long when that
    /// is known.
    fn resuming_http_stream(
        &self,
        url: String,
        headers: HeaderMap,
        filename: String,
        range: Option<Range<u64>>,
        response: reqwest::Response,
        expected_size: Option<u64>,
    ) -> HFByteStream {
        let state = ResumingStream {
            repo: self.clone(),
            budget: retry::ResumeBudget::new(self.hf_client.retry_config(), 0),
            body: body_stream(response),
            bytes_received: 0,
            url,
            headers,
            filename,
            range,
        };
        Box::new(Box::pin(futures::stream::try_unfold(state, move |mut state| async move {
            loop {
                match state.body.next().await {
                    Some(Ok(chunk)) => {
                        state.bytes_received += chunk.len() as u64;
                        return Ok(Some((chunk, state)));
                    },
                    Some(Err(err)) => {
                        state.budget.wait_to_resume(err, state.bytes_received).await?;
                        let (response, offset) = state
                            .repo
                            .resumed_get(
                                &state.url,
                                &state.headers,
                                &state.filename,
                                state.range.as_ref(),
                                state.bytes_received,
                            )
                            .await?;
                        if offset != state.bytes_received {
                            return Err(HFError::MalformedResponse {
                                what: "partial content when resuming the download stream".to_string(),
                                url: Some(state.url),
                            });
                        }
                        state.body = body_stream(response);
                    },
                    None => {
                        check_downloaded_size(&state.filename, expected_size, state.bytes_received)?;
                        return Ok(None);
                    },
                }
            }
        })))
    }

    async fn download_file_stream_impl(
        &self,
        params: DownloadFileStreamParams,
    ) -> HFResult<(Option<u64>, HFByteStream)> {
        let download_source = self.resolve_download_source(&params).await?;
        #[cfg_attr(target_family = "wasm", allow(unused_variables))]
        let is_xet = matches!(download_source, DownloadSource::Xet { .. });
        let (content_length, stream) = match download_source {
            DownloadSource::Xet { content_length, stream } => (content_length, stream),
            DownloadSource::Http { ref url } => {
                let headers = self.hf_client.auth_headers();
                let (response, _) = self
                    .resumed_get(url, &headers, &params.filename, params.range.as_ref(), 0)
                    .await?;
                let content_length = extract_file_size(&response);
                let stream = self.resuming_http_stream(
                    url.clone(),
                    headers,
                    params.filename.clone(),
                    params.range.clone(),
                    response,
                    content_length,
                );
                (content_length, stream)
            },
        };

        let total_bytes = content_length.unwrap_or(0);
        params.progress.emit(DownloadEvent::Start {
            total_files: 1,
            total_bytes,
        });
        let wrapped = if !is_xet {
            let download_progress = DownloadProgress::new(&params.progress);
            wrap_stream_with_download_progress(stream, params.progress, params.filename, total_bytes, download_progress)
        } else {
            wrap_stream_with_progress(stream, params.progress, params.filename, total_bytes)
        };
        #[cfg(target_family = "wasm")]
        let wrapped = buffer_wasm_stream(wrapped);
        Ok((content_length, wrapped))
    }

    async fn download_file_to_bytes_impl(&self, params: DownloadFileStreamParams) -> HFResult<bytes::Bytes> {
        let url = match self.resolve_download_source(&params).await? {
            DownloadSource::Xet { content_length, stream } => {
                let total_bytes = content_length.unwrap_or(0);
                params.progress.emit(DownloadEvent::Start {
                    total_files: 1,
                    total_bytes,
                });
                return collect_bytes(wrap_stream_with_progress(stream, params.progress, params.filename, total_bytes))
                    .await;
            },
            DownloadSource::Http { url } => url,
        };

        let headers = self.hf_client.auth_headers();
        let buffer = Mutex::new(bytes::BytesMut::new());
        let bytes_received = AtomicU64::new(0);
        let total_bytes = AtomicU64::new(0);
        let expected_size = Mutex::new(None);
        let started = AtomicBool::new(false);
        let download_progress = DownloadProgress::new(&params.progress);
        let file_progress = download_progress.track_file(0);
        retry::resume_on_body_error(self.hf_client.retry_config(), &bytes_received, || async {
            let resume_from = bytes_received.load(Ordering::Relaxed);
            if resume_from > 0 && Some(resume_from) == *expected_size.lock().unwrap_or_else(PoisonError::into_inner) {
                return Ok(());
            }
            let (response, offset) = self
                .resumed_get(&url, &headers, &params.filename, params.range.as_ref(), resume_from)
                .await?;
            if !started.swap(true, Ordering::Relaxed) {
                let size = extract_file_size(&response);
                *expected_size.lock().unwrap_or_else(PoisonError::into_inner) = size;
                let total = size.unwrap_or(0);
                total_bytes.store(total, Ordering::Relaxed);
                let _ = download_progress.add_expected(total);
                params.progress.emit(DownloadEvent::Start {
                    total_files: 1,
                    total_bytes: total,
                });
            }
            let total = total_bytes.load(Ordering::Relaxed);
            buffer.lock().unwrap_or_else(PoisonError::into_inner).truncate(offset as usize);
            bytes_received.store(offset, Ordering::Relaxed);
            file_progress.advance(offset);

            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                let bytes_completed = {
                    let mut buffer = buffer.lock().unwrap_or_else(PoisonError::into_inner);
                    buffer.extend_from_slice(&chunk);
                    buffer.len() as u64
                };
                bytes_received.store(bytes_completed, Ordering::Relaxed);
                let reported = file_progress.advance(bytes_completed);
                file_progress.emit();
                params.progress.emit(DownloadEvent::Progress {
                    files: vec![FileProgress {
                        filename: params.filename.clone(),
                        bytes_completed: reported,
                        total_bytes: total,
                        status: FileStatus::InProgress,
                    }],
                });
            }
            Ok(())
        })
        .await?;
        check_downloaded_size(
            &params.filename,
            expected_size.into_inner().unwrap_or_else(PoisonError::into_inner),
            bytes_received.load(Ordering::Relaxed),
        )?;
        params.progress.emit(DownloadEvent::Complete);
        Ok(buffer.into_inner().unwrap_or_else(PoisonError::into_inner).freeze())
    }

    #[cfg(not(target_family = "wasm"))]
    async fn download_file_to_local_dir(&self, params: &DownloadFileParams) -> HFResult<PathBuf> {
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let repo_path = self.repo_path();
        let url = self
            .hf_client
            .download_url(self.repo_type.url_prefix(), &repo_path, revision, &params.filename)?;

        let headers = self.hf_client.auth_headers();
        let head_response = self.hf_client.head_with_relative_redirects(&url, &headers).await?;
        let head_response = if head_response.status().is_redirection() {
            head_response
        } else {
            self.hf_client
                .check_response(
                    head_response,
                    Some(&repo_path),
                    crate::error::NotFoundContext::Entry {
                        path: params.filename.clone(),
                    },
                )
                .await?
        };

        let has_xet_hash = head_response.headers().get(constants::HEADER_X_XET_HASH).is_some();
        let file_size = if has_xet_hash {
            extract_xet_file_size(&head_response, &params.filename)?
        } else {
            extract_file_size(&head_response).unwrap_or(0)
        };

        if params.emit_start {
            params.progress.emit(DownloadEvent::Start {
                total_files: 1,
                total_bytes: file_size,
            });
        }

        if has_xet_hash {
            let local_dir = params.local_dir.as_ref().unwrap();
            return self
                .xet_download_to_local_dir(
                    revision,
                    &params.filename,
                    local_dir,
                    &head_response,
                    file_size,
                    &params.download_progress,
                )
                .await;
        }

        let local_dir = params.local_dir.as_ref().unwrap();
        let dest_path = local_dir.join(&params.filename);

        self.http_download_to_file(
            &url,
            &dest_path,
            &params.filename,
            extract_file_size(&head_response),
            &params.progress,
            &params.download_progress,
        )
        .await?;
        params.progress.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: params.filename.clone(),
                bytes_completed: file_size,
                total_bytes: file_size,
                status: FileStatus::Complete,
            }],
        });

        Ok(dest_path)
    }

    /// Resolve a file from the local cache without making network requests.
    /// Matches Python's `try_to_load_from_cache`: checks the snapshot pointer
    /// first, then consults `.no_exist` markers for negative cache hits.
    #[cfg(not(target_family = "wasm"))]
    fn resolve_from_cache_only(&self, repo_folder: &str, revision: &str, filename: &str) -> HFResult<PathBuf> {
        let cache_dir = self.hf_client.cache_dir();

        let commit_hash = if cache::is_commit_hash(revision) {
            Some(revision.to_string())
        } else {
            let ref_path = cache::ref_path(cache_dir, repo_folder, revision);
            std::fs::read_to_string(&ref_path).ok().map(|s| s.trim().to_string())
        };

        if let Some(ref hash) = commit_hash {
            let snap = cache::snapshot_path(cache_dir, repo_folder, hash, filename);
            if snap.exists() {
                return Ok(snap);
            }
            if cache::no_exist_path(cache_dir, repo_folder, hash, filename).exists() {
                return Err(HFError::EntryNotFound {
                    path: filename.to_string(),
                    repo_id: String::new(),
                    context: None,
                });
            }
        }

        Err(HFError::LocalEntryNotFound {
            path: filename.to_string(),
        })
    }

    /// Resolve the cached etag for a file by reading the symlink target in snapshots/.
    /// If the snapshot is a regular file because symlinks are unavailable,
    /// `read_link` returns `None` and conditional requests are skipped.
    #[cfg(not(target_family = "wasm"))]
    fn find_cached_etag(&self, repo_folder: &str, revision: &str, filename: &str) -> Option<String> {
        let cache_dir = self.hf_client.cache_dir();

        let commit_hash = if cache::is_commit_hash(revision) {
            Some(revision.to_string())
        } else {
            let ref_path = cache::ref_path(cache_dir, repo_folder, revision);
            std::fs::read_to_string(&ref_path).ok().map(|s| s.trim().to_string())
        };

        let hash = commit_hash?;
        let snap = cache::snapshot_path(cache_dir, repo_folder, &hash, filename);
        let target = std::fs::read_link(&snap).ok()?;
        target.file_name()?.to_str().map(|s| s.to_string())
    }

    #[cfg(not(target_family = "wasm"))]
    async fn download_file_to_cache(&self, params: &DownloadFileParams) -> HFResult<PathBuf> {
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let cache_dir = self.hf_client.cache_dir();
        let repo_folder = cache::repo_folder_name(&self.repo_path(), self.repo_type.plural());
        let force_download = params.force_download;

        if cache::is_commit_hash(revision) && !force_download {
            let snap = cache::snapshot_path(cache_dir, &repo_folder, revision, &params.filename);
            if snap.exists() {
                return Ok(snap);
            }
        }

        if params.local_files_only {
            return self.resolve_from_cache_only(&repo_folder, revision, &params.filename);
        }

        let result = self
            .download_file_to_cache_network(params, revision, cache_dir, &repo_folder, force_download)
            .await;

        match &result {
            Err(e) if e.is_transient() && !force_download => self
                .resolve_from_cache_only(&repo_folder, revision, &params.filename)
                .or(result),
            _ => result,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    async fn download_file_to_cache_network(
        &self,
        params: &DownloadFileParams,
        revision: &str,
        cache_dir: &Path,
        repo_folder: &str,
        force_download: bool,
    ) -> HFResult<PathBuf> {
        let repo_path = self.repo_path();
        let url = self
            .hf_client
            .download_url(self.repo_type.url_prefix(), &repo_path, revision, &params.filename)?;

        let cached_etag = if !force_download {
            self.find_cached_etag(repo_folder, revision, &params.filename)
        } else {
            None
        };

        let mut head_headers = self.hf_client.auth_headers();
        if let Some(ref etag_val) = cached_etag
            && let Ok(hv) = reqwest::header::HeaderValue::from_str(&format!("\"{etag_val}\""))
        {
            head_headers.insert(IF_NONE_MATCH, hv);
        }

        let head_response = self.hf_client.head_with_relative_redirects(&url, &head_headers).await?;

        let status = head_response.status();

        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(mark_no_exist_and_return_error(
                cache_dir,
                repo_folder,
                revision,
                &head_response,
                &repo_path,
                &params.filename,
            )
            .await);
        }

        if status == reqwest::StatusCode::NOT_MODIFIED {
            let etag = cached_etag
                .ok_or_else(|| HFError::malformed_response_at("304 Not Modified without cached ETag", url.clone()))?;
            let commit_hash = match extract_commit_hash(&head_response) {
                Some(commit_hash) => commit_hash,
                None if cache::is_commit_hash(revision) => revision.to_string(),
                None => cache::read_ref(cache_dir, repo_folder, revision).await?.ok_or_else(|| {
                    HFError::malformed_response_at("304 Not Modified without cached commit hash", url.clone())
                })?,
            };
            let lock = cache::acquire_lock(cache_dir, repo_folder, &etag).await?;
            return finalize_cached_file(
                &lock,
                CachedFileTarget {
                    cache_dir,
                    repo_folder,
                    revision,
                    commit_hash: &commit_hash,
                    filename: &params.filename,
                    etag: &etag,
                },
                false,
            )
            .await;
        }

        let etag = extract_etag(&head_response)
            .ok_or_else(|| HFError::malformed_response_at("missing ETag header", url.clone()));
        let commit_hash = extract_commit_hash(&head_response);
        let xet_hash = extract_xet_hash(&head_response);
        let xet_file_size = xet_hash
            .as_ref()
            .map(|_| extract_xet_file_size(&head_response, &params.filename));
        let http_file_size = extract_file_size(&head_response);
        let file_size = match &xet_file_size {
            Some(xet_file_size) => xet_file_size.as_ref().map_or(0, |size| *size),
            None => http_file_size.unwrap_or_else(|| {
                tracing::warn!(url = %url, "missing or invalid Content-Length/X-Linked-Size header, defaulting file size to 0");
                0
            }),
        };

        if !status.is_success() && !status.is_redirection() {
            self.hf_client
                .check_response(
                    head_response,
                    Some(&repo_path),
                    crate::error::NotFoundContext::Entry {
                        path: params.filename.clone(),
                    },
                )
                .await?;
        }

        let etag = etag?;
        let commit_hash =
            commit_hash.ok_or_else(|| HFError::malformed_response_at("missing X-Repo-Commit header", url.clone()))?;

        if params.emit_start {
            params.progress.emit(DownloadEvent::Start {
                total_files: 1,
                total_bytes: file_size,
            });
        }

        let snapshot_path = cache::snapshot_path(cache_dir, repo_folder, &commit_hash, &params.filename);
        if snapshot_path.exists() && !force_download {
            if !cache::is_commit_hash(revision)
                && let Err(error) = cache::write_ref(cache_dir, repo_folder, revision, &commit_hash).await
            {
                tracing::debug!(%error, revision, %commit_hash, "failed to update cache ref for existing snapshot");
            }
            params.progress.emit(DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: params.filename.clone(),
                    bytes_completed: file_size,
                    total_bytes: file_size,
                    status: FileStatus::Complete,
                }],
            });
            return Ok(snapshot_path);
        }

        if let Some(xet_file_size) = xet_file_size {
            let xet_hash =
                xet_hash.ok_or_else(|| HFError::malformed_response_at("missing X-Xet-Hash header", url.clone()))?;
            let blob = cache::blob_path(cache_dir, repo_folder, &etag);
            let lock = cache::acquire_lock(cache_dir, repo_folder, &etag).await?;
            if snapshot_path.exists() && !force_download {
                if !cache::is_commit_hash(revision)
                    && let Err(error) = cache::write_ref(cache_dir, repo_folder, revision, &commit_hash).await
                {
                    tracing::debug!(%error, revision, %commit_hash, "failed to update cache ref for existing snapshot");
                }
                params.progress.emit(DownloadEvent::Progress {
                    files: vec![FileProgress {
                        filename: params.filename.clone(),
                        bytes_completed: file_size,
                        total_bytes: file_size,
                        status: FileStatus::Complete,
                    }],
                });
                return Ok(snapshot_path);
            }
            let new_blob = !blob.exists();
            if new_blob || force_download {
                if let Some(parent) = blob.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                self.xet_download_to_blob(
                    revision,
                    &params.filename,
                    &xet_hash,
                    xet_file_size?,
                    &blob,
                    &params.download_progress,
                )
                .await?;
            }

            return finalize_cached_file(
                &lock,
                CachedFileTarget {
                    cache_dir,
                    repo_folder,
                    revision,
                    commit_hash: &commit_hash,
                    filename: &params.filename,
                    etag: &etag,
                },
                new_blob,
            )
            .await;
        }

        let blob = cache::blob_path(cache_dir, repo_folder, &etag);
        let lock = cache::acquire_lock(cache_dir, repo_folder, &etag).await?;

        if snapshot_path.exists() && !force_download {
            if !cache::is_commit_hash(revision)
                && let Err(error) = cache::write_ref(cache_dir, repo_folder, revision, &commit_hash).await
            {
                tracing::debug!(%error, revision, %commit_hash, "failed to update cache ref for existing snapshot");
            }
            params.progress.emit(DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: params.filename.clone(),
                    bytes_completed: file_size,
                    total_bytes: file_size,
                    status: FileStatus::Complete,
                }],
            });
            return Ok(snapshot_path);
        }

        if blob.exists() && !force_download {
            params.progress.emit(DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: params.filename.clone(),
                    bytes_completed: file_size,
                    total_bytes: file_size,
                    status: FileStatus::Complete,
                }],
            });
            return finalize_cached_file(
                &lock,
                CachedFileTarget {
                    cache_dir,
                    repo_folder,
                    revision,
                    commit_hash: &commit_hash,
                    filename: &params.filename,
                    etag: &etag,
                },
                false,
            )
            .await;
        }

        let new_blob = !blob.exists();
        let incomplete_path = PathBuf::from(format!("{}.incomplete", blob.display()));
        if let Some(parent) = incomplete_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        self.http_download_to_file(
            &url,
            &incomplete_path,
            &params.filename,
            http_file_size,
            &params.progress,
            &params.download_progress,
        )
        .await?;
        params.progress.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: params.filename.clone(),
                bytes_completed: file_size,
                total_bytes: file_size,
                status: FileStatus::Complete,
            }],
        });
        std::fs::rename(&incomplete_path, &blob)?;

        finalize_cached_file(
            &lock,
            CachedFileTarget {
                cache_dir,
                repo_folder,
                revision,
                commit_hash: &commit_hash,
                filename: &params.filename,
                etag: &etag,
            },
            new_blob,
        )
        .await
    }

    #[cfg(not(target_family = "wasm"))]
    async fn resolve_commit_hash(&self, revision: &str) -> HFResult<String> {
        if cache::is_commit_hash(revision) {
            return Ok(revision.to_string());
        }
        #[derive(Deserialize)]
        struct ShaOnly {
            sha: Option<String>,
        }
        let repo_path = self.repo_path();
        let info: ShaOnly = self.fetch_repo_info(Some(revision.to_string()), None).await?;
        info.sha.ok_or_else(|| {
            HFError::malformed_response(format!("repo info for {}@{} returned no commit sha", repo_path, revision))
        })
    }

    #[cfg(not(target_family = "wasm"))]
    async fn list_filtered_files(
        &self,
        revision: &str,
        allow_patterns: Option<&Vec<String>>,
        ignore_patterns: Option<&Vec<String>>,
    ) -> HFResult<Vec<String>> {
        let stream = self.list_tree().revision(revision.to_string()).recursive(true).send()?;
        futures::pin_mut!(stream);

        let mut filenames: Vec<String> = Vec::new();
        while let Some(entry) = stream.next().await {
            let entry = entry?;
            if let RepoTreeEntry::File { path, .. } = entry {
                filenames.push(path);
            }
        }

        if let Some(allow) = allow_patterns {
            filenames.retain(|f| matches_any_glob(allow, f));
        }
        if let Some(ignore) = ignore_patterns {
            filenames.retain(|f| !matches_any_glob(ignore, f));
        }

        Ok(filenames)
    }

    #[cfg(not(target_family = "wasm"))]
    async fn snapshot_download_impl(&self, params: SnapshotDownloadParams) -> HFResult<PathBuf> {
        if params.local_dir.is_none() && !self.hf_client.cache_enabled() {
            return Err(HFError::CacheNotEnabled);
        }
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let max_workers = params.max_workers.unwrap_or(8);
        let repo_folder = cache::repo_folder_name(&self.repo_path(), self.repo_type.plural());
        let cache_dir = self.hf_client.cache_dir();

        if params.local_files_only {
            let commit_hash = if cache::is_commit_hash(revision) {
                revision.to_string()
            } else {
                cache::read_ref(cache_dir, &repo_folder, revision).await?.ok_or_else(|| {
                    HFError::LocalEntryNotFound {
                        path: format!("{}/{}", repo_folder, revision),
                    }
                })?
            };
            let snapshot_dir = cache_dir.join(&repo_folder).join("snapshots").join(&commit_hash);
            if snapshot_dir.exists() {
                return Ok(snapshot_dir);
            }
            return Err(HFError::LocalEntryNotFound {
                path: format!("{}/{}", repo_folder, commit_hash),
            });
        }

        let commit_hash = self.resolve_commit_hash(revision).await?;

        let mut filenames = self
            .list_filtered_files(&commit_hash, params.allow_patterns.as_ref(), params.ignore_patterns.as_ref())
            .await?;
        // The listing comes from the server: a path that would land outside `local_dir` or the
        // snapshot folder fails the whole snapshot before anything is written.
        for filename in &filenames {
            ensure_relative_repo_path(filename).map_err(HFError::malformed_response)?;
        }

        let total_files = filenames.len();
        let force = params.force_download;

        let mut cached_filenames = Vec::new();
        if !force && params.local_dir.is_none() {
            filenames.retain(|f| {
                if cache::snapshot_path(cache_dir, &repo_folder, &commit_hash, f).exists() {
                    cached_filenames.push(f.clone());
                    false
                } else {
                    true
                }
            });
        }

        let repo_path = self.repo_path();
        let repo_path_ref = &repo_path;
        let commit_hash_ref = &commit_hash;
        let mut head_futs = Vec::with_capacity(filenames.len());
        for filename in &filenames {
            let auth = self.hf_client.auth_headers();
            let filename = filename.clone();
            let repo_folder_ref = &repo_folder;
            head_futs.push(async move {
                    let url = self
                        .hf_client
                        .download_url(self.repo_type.url_prefix(), repo_path_ref, commit_hash_ref, &filename)?;
                    let resp = self.hf_client.head_with_relative_redirects(&url, &auth).await?;
                    // Per-file 404 resilience: write a .no_exist marker and skip
                    // the file rather than aborting the entire snapshot download.
                    // This matches the Python huggingface_hub library behavior.
                    // Alternative: since the file list comes from list_repo_tree
                    // on a pinned commit, a 404 here is unexpected and could be
                    // treated as an error instead.
                    if resp.status() == reqwest::StatusCode::NOT_FOUND {
                        if let Some(commit) = extract_commit_hash(&resp) {
                            let no_exist = cache::no_exist_path(cache_dir, repo_folder_ref, &commit, &filename);
                            if let Some(parent) = no_exist.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(&no_exist, b"");
                        }
                        return Ok::<_, HFError>(None);
                    } else if !resp.status().is_success() && !resp.status().is_redirection() {
                        let context = Box::new(crate::error::HttpErrorContext::from_response(resp).await);
                        return Err(HFError::Http { context });
                    }
                    let etag = extract_etag(&resp).ok_or_else(|| {
                        HFError::malformed_response_at(format!("missing ETag header for {filename}"), url.clone())
                    })?;
                    let commit = extract_commit_hash(&resp).unwrap_or_else(|| commit_hash_ref.clone());
                    let xet_hash = extract_xet_hash(&resp);
                    let (file_size, size_error) = if xet_hash.is_some() {
                        match extract_xet_file_size(&resp, &filename) {
                            Ok(size) => (size, None),
                            Err(error) => (0, Some(error)),
                        }
                    } else {
                        let size = extract_file_size(&resp).unwrap_or_else(|| {
                            tracing::warn!(file = %filename, "missing or invalid Content-Length/X-Linked-Size header, defaulting file size to 0");
                            0
                        });
                        (size, None)
                    };
                    let location = Some(resp.url().to_string());
                    let meta = FileMetadataInfo {
                        filename,
                        etag,
                        commit_hash: commit,
                        xet_hash,
                        file_size,
                        location,
                    };
                    Ok::<_, HFError>(Some((meta, size_error)))
            });
        }

        let head_results: Vec<(FileMetadataInfo, Option<HFError>)> = futures::stream::iter(head_futs)
            .buffer_unordered(max_workers)
            .try_collect::<Vec<Option<(FileMetadataInfo, Option<HFError>)>>>()
            .await?
            .into_iter()
            .flatten()
            .collect();
        let mut xet_size_errors: HashMap<String, HFError> = HashMap::new();
        let mut file_metas = Vec::with_capacity(head_results.len());
        for (meta, size_error) in head_results {
            if let Some(error) = size_error {
                xet_size_errors.insert(meta.filename.clone(), error);
            }
            file_metas.push(meta);
        }

        let total_bytes: u64 = file_metas.iter().map(|m| m.file_size).sum();
        params.progress.emit(DownloadEvent::Start {
            total_files,
            total_bytes,
        });
        let download_progress = DownloadProgress::new(&params.progress);
        if !cached_filenames.is_empty() {
            params.progress.emit(DownloadEvent::Progress {
                files: cached_filenames
                    .iter()
                    .map(|f| FileProgress {
                        filename: f.clone(),
                        bytes_completed: 0,
                        total_bytes: 0,
                        status: FileStatus::Complete,
                    })
                    .collect(),
            });
        }

        let mut xet_metas = Vec::new();
        let mut non_xet_filenames = Vec::new();

        if let Some(ref local_dir) = params.local_dir {
            let mut local_cached = Vec::new();
            for meta in file_metas {
                let dest = local_dir.join(&meta.filename);
                if dest.exists() && !force {
                    local_cached.push(meta.filename);
                    continue;
                }
                if meta.xet_hash.is_some() {
                    xet_metas.push(meta);
                } else {
                    non_xet_filenames.push(meta.filename);
                }
            }
            if !local_cached.is_empty() {
                params.progress.emit(DownloadEvent::Progress {
                    files: local_cached
                        .iter()
                        .map(|f| FileProgress {
                            filename: f.clone(),
                            bytes_completed: 0,
                            total_bytes: 0,
                            status: FileStatus::Complete,
                        })
                        .collect(),
                });
            }

            let xet_batch_fut = async {
                if xet_metas.is_empty() {
                    return Ok::<_, HFError>(());
                }
                let mut batch_files = Vec::with_capacity(xet_metas.len());
                for m in &xet_metas {
                    if let Some(error) = xet_size_errors.remove(&m.filename) {
                        return Err(error);
                    }
                    batch_files.push(crate::xet::XetBatchFile {
                        hash: m.xet_hash.as_ref().unwrap().clone(),
                        file_size: m.file_size,
                        path: local_dir.join(&m.filename),
                        filename: m.filename.clone(),
                    });
                }
                self.xet_download_batch(&commit_hash, &batch_files, &download_progress).await?;
                Ok(())
            };

            let non_xet_dl_params = build_download_params(
                &repo_path,
                &non_xet_filenames,
                &commit_hash,
                params.force_download,
                Some(local_dir.clone()),
                &params.progress,
                &download_progress,
            );
            let non_xet_fut = async {
                download_concurrently(self, &non_xet_dl_params, max_workers).await?;
                Ok::<_, HFError>(())
            };

            tokio::try_join!(xet_batch_fut, non_xet_fut)?;
            params.progress.emit(DownloadEvent::Complete);
            return Ok(local_dir.clone());
        }

        // Cache mode
        let mut cached_progress: Vec<FileProgress> = Vec::new();
        for meta in file_metas {
            let blob = cache::blob_path(cache_dir, &repo_folder, &meta.etag);
            let pointer = cache::snapshot_path(cache_dir, &repo_folder, &meta.commit_hash, &meta.filename);
            if pointer.exists() && !force {
                cached_progress.push(FileProgress {
                    filename: meta.filename.clone(),
                    bytes_completed: meta.file_size,
                    total_bytes: meta.file_size,
                    status: FileStatus::Complete,
                });
                continue;
            }
            if blob.exists() && !force {
                let lock = cache::acquire_lock(cache_dir, &repo_folder, &meta.etag).await?;
                if pointer.exists() || blob.exists() {
                    if !pointer.exists() {
                        cache::create_pointer_symlink(
                            &lock,
                            cache_dir,
                            &repo_folder,
                            &meta.commit_hash,
                            &meta.filename,
                            &meta.etag,
                            false,
                        )
                        .await?;
                    }
                    cached_progress.push(FileProgress {
                        filename: meta.filename.clone(),
                        bytes_completed: meta.file_size,
                        total_bytes: meta.file_size,
                        status: FileStatus::Complete,
                    });
                    continue;
                }
            }
            if meta.xet_hash.is_some() {
                xet_metas.push(meta);
            } else {
                non_xet_filenames.push(meta.filename);
            }
        }
        if !cached_progress.is_empty() {
            params.progress.emit(DownloadEvent::Progress { files: cached_progress });
        }

        let xet_batch_fut = async {
            if xet_metas.is_empty() {
                return Ok::<_, HFError>(());
            }

            let mut groups: HashMap<String, Vec<FileMetadataInfo>> = HashMap::new();
            for meta in xet_metas {
                groups.entry(meta.etag.clone()).or_default().push(meta);
            }

            let mut etags: Vec<String> = groups.keys().cloned().collect();
            etags.sort_unstable();
            let mut locks = HashMap::with_capacity(etags.len());
            for etag in &etags {
                locks.insert(etag.clone(), cache::acquire_lock(cache_dir, &repo_folder, etag).await?);
            }

            let mut batch_files = Vec::new();
            let mut pending_groups = Vec::new();
            let mut locked_cached_progress = Vec::new();
            for etag in etags {
                let metas = groups.remove(&etag).unwrap_or_default();
                let missing_metas: Vec<FileMetadataInfo> = metas
                    .into_iter()
                    .filter(|meta| {
                        force
                            || !cache::snapshot_path(cache_dir, &repo_folder, &meta.commit_hash, &meta.filename)
                                .exists()
                    })
                    .collect();
                if missing_metas.is_empty() {
                    continue;
                }

                let blob = cache::blob_path(cache_dir, &repo_folder, &etag);
                let lock = locks
                    .get(&etag)
                    .ok_or_else(|| HFError::Other(format!("missing cache lock for Xet ETag {etag}")))?;
                if blob.exists() && !force {
                    for meta in missing_metas {
                        cache::create_pointer_symlink(
                            lock,
                            cache_dir,
                            &repo_folder,
                            &meta.commit_hash,
                            &meta.filename,
                            &meta.etag,
                            false,
                        )
                        .await?;
                        locked_cached_progress.push(FileProgress {
                            filename: meta.filename,
                            bytes_completed: meta.file_size,
                            total_bytes: meta.file_size,
                            status: FileStatus::Complete,
                        });
                    }
                    continue;
                }

                let new_blob = !blob.exists();
                let representative = missing_metas
                    .first()
                    .ok_or_else(|| HFError::Other(format!("missing Xet metadata for ETag {etag}")))?;
                let xet_hash = representative.xet_hash.clone().ok_or_else(|| {
                    HFError::malformed_response(format!("missing Xet hash for {}", representative.filename))
                })?;
                if let Some(error) = xet_size_errors.remove(&representative.filename) {
                    return Err(error);
                }
                batch_files.push(crate::xet::XetBatchFile {
                    hash: xet_hash,
                    file_size: representative.file_size,
                    path: blob,
                    filename: representative.filename.clone(),
                });
                pending_groups.push((etag, new_blob, missing_metas));
            }

            if !locked_cached_progress.is_empty() {
                params.progress.emit(DownloadEvent::Progress {
                    files: locked_cached_progress,
                });
            }
            self.xet_download_batch(&commit_hash, &batch_files, &download_progress).await?;

            for (etag, new_blob, metas) in pending_groups {
                let lock = locks
                    .get(&etag)
                    .ok_or_else(|| HFError::Other(format!("missing cache lock for Xet ETag {etag}")))?;
                let mut blob_must_be_preserved = !new_blob;
                let last_index = metas.len().saturating_sub(1);
                for (index, meta) in metas.into_iter().enumerate() {
                    let move_blob = new_blob && !blob_must_be_preserved && index == last_index;
                    let result = cache::create_pointer_symlink(
                        lock,
                        cache_dir,
                        &repo_folder,
                        &meta.commit_hash,
                        &meta.filename,
                        &meta.etag,
                        move_blob,
                    )
                    .await?;
                    if result.references_blob {
                        blob_must_be_preserved = true;
                    }
                }
            }
            Ok(())
        };

        let non_xet_dl_params = build_download_params(
            &repo_path,
            &non_xet_filenames,
            &commit_hash,
            params.force_download,
            None,
            &params.progress,
            &download_progress,
        );
        let non_xet_fut = async {
            download_concurrently(self, &non_xet_dl_params, max_workers).await?;
            Ok::<_, HFError>(())
        };

        tokio::try_join!(xet_batch_fut, non_xet_fut)?;

        if !cache::is_commit_hash(revision) {
            cache::write_ref(cache_dir, &repo_folder, revision, &commit_hash).await?;
        }

        params.progress.emit(DownloadEvent::Complete);
        Ok(cache_dir.join(&repo_folder).join("snapshots").join(&commit_hash))
    }
}

#[cfg(not(target_family = "wasm"))]
async fn mark_no_exist_and_return_error(
    cache_dir: &Path,
    repo_folder: &str,
    revision: &str,
    response: &reqwest::Response,
    repo_id: &str,
    filename: &str,
) -> HFError {
    if let Some(commit_hash) = extract_commit_hash(response) {
        let no_exist = cache::no_exist_path(cache_dir, repo_folder, &commit_hash, filename);
        if let Some(parent) = no_exist.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&no_exist, b"");
        if !cache::is_commit_hash(revision) {
            let _ = cache::write_ref(cache_dir, repo_folder, revision, &commit_hash).await;
        }
    }
    HFError::EntryNotFound {
        path: filename.to_string(),
        repo_id: repo_id.to_string(),
        context: None,
    }
}

#[cfg(not(target_family = "wasm"))]
async fn finalize_cached_file(
    lock: &cache::CacheLock,
    target: CachedFileTarget<'_>,
    new_blob: bool,
) -> HFResult<PathBuf> {
    cache::create_pointer_symlink(
        lock,
        target.cache_dir,
        target.repo_folder,
        target.commit_hash,
        target.filename,
        target.etag,
        new_blob,
    )
    .await?;
    if !cache::is_commit_hash(target.revision) {
        cache::write_ref(target.cache_dir, target.repo_folder, target.revision, target.commit_hash).await?;
    }
    Ok(cache::snapshot_path(target.cache_dir, target.repo_folder, target.commit_hash, target.filename))
}

#[cfg(not(target_family = "wasm"))]
fn build_download_params(
    _repo_id: &str,
    filenames: &[String],
    commit_hash: &str,
    force_download: bool,
    local_dir: Option<PathBuf>,
    progress: &Option<Progress>,
    download_progress: &DownloadProgress,
) -> Vec<DownloadFileParams> {
    filenames
        .iter()
        .map(|filename| DownloadFileParams {
            filename: filename.clone(),
            local_dir: local_dir.clone(),
            revision: Some(commit_hash.to_string()),
            force_download,
            local_files_only: false,
            progress: progress.clone(),
            download_progress: download_progress.clone(),
            emit_start: false,
        })
        .collect()
}

#[cfg(not(target_family = "wasm"))]
async fn download_concurrently<T: RepoType>(
    api: &HFRepository<T>,
    params: &[DownloadFileParams],
    max_workers: usize,
) -> HFResult<Vec<PathBuf>> {
    let mut download_futs = Vec::with_capacity(params.len());
    for file_params in params {
        download_futs.push(api.download_file_inner(file_params));
    }
    futures::stream::iter(download_futs)
        .buffer_unordered(max_workers)
        .try_collect()
        .await
}

/// Writes `response`'s body to `file`, keeping `bytes_written` at the file's total length so an
/// interrupted download can resume from it.
#[cfg(not(target_family = "wasm"))]
async fn stream_response_to_file_with_progress(
    response: reqwest::Response,
    mut file: std::fs::File,
    handler: &Option<Progress>,
    filename: &str,
    total_bytes: u64,
    bytes_written: &AtomicU64,
    file_progress: &crate::progress::DownloadProgressFile,
) -> HFResult<()> {
    let mut stream = response.bytes_stream();

    if !file_progress.is_started() {
        file_progress.mark_started();
        handler.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: filename.to_string(),
                bytes_completed: 0,
                total_bytes,
                status: FileStatus::Started,
            }],
        });
    }

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        let bytes_completed = bytes_written.fetch_add(chunk.len() as u64, Ordering::Relaxed) + chunk.len() as u64;
        let reported = file_progress.advance(bytes_completed);
        file_progress.emit();
        handler.emit(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: filename.to_string(),
                bytes_completed: reported,
                total_bytes,
                status: FileStatus::InProgress,
            }],
        });
    }
    file.flush()?;
    Ok(())
}

/// Fails when a download that should be `expected` bytes long ended up `actual` bytes long,
/// mirroring `huggingface_hub`'s consistency check.
fn check_downloaded_size(filename: &str, expected: Option<u64>, actual: u64) -> HFResult<()> {
    match expected {
        Some(expected) if expected != actual => Err(HFError::DownloadSizeMismatch {
            path: filename.to_string(),
            expected,
            actual,
        }),
        _ => Ok(()),
    }
}

/// `Range` header for the part of `range` (or of the whole file) after its first `resume_from`
/// bytes, mirroring `huggingface_hub`'s `_adjust_range_header`.
fn resume_range_header(range: Option<&Range<u64>>, resume_from: u64) -> Option<String> {
    match range {
        Some(range) => Some(format!("bytes={}-{}", range.start + resume_from, range.end.saturating_sub(1))),
        None if resume_from > 0 => Some(format!("bytes={resume_from}-")),
        None => None,
    }
}

struct ResumingStream<T: RepoType> {
    repo: HFRepository<T>,
    budget: retry::ResumeBudget,
    body: HFByteStream,
    bytes_received: u64,
    url: String,
    headers: HeaderMap,
    filename: String,
    range: Option<Range<u64>>,
}

fn body_stream(response: reqwest::Response) -> HFByteStream {
    Box::new(Box::pin(response.bytes_stream().map(|r| r.map_err(HFError::from))))
}

async fn collect_bytes(mut stream: HFByteStream) -> HFResult<bytes::Bytes> {
    let mut buf = bytes::BytesMut::new();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk?);
    }
    Ok(buf.freeze())
}

/// Decouple the inner byte stream from the JS-side `ReadableStream` reader cadence on wasm.
///
/// `wasm_streams::ReadableStream::from_stream` builds the JS stream with `QueuingStrategy(0.0)`
/// (HWM=0) — the underlying Rust stream is only polled when JS calls `reader.read()`. For the xet
/// download path, slow JS-side consumption then propagates through hf-xet's term-permit semaphore
/// (`AdjustableSemaphore` in `file_reconstructor.rs`) and stalls xorb fetching. Browsers differ in
/// how aggressively they schedule the `pull` callback, so the effect is intermittent.
///
/// This pump task drains the inner stream into a small bounded channel under `spawn_local`. JS
/// `reader.read()` now pulls from the local channel (cheap) instead of gating the live xet
/// pipeline; xet keeps making progress as long as the channel has room. The channel depth bounds
/// the extra in-flight bytes — at most `depth * max_chunk_size` beyond what xet already buffers.
#[cfg(target_family = "wasm")]
pub(crate) fn buffer_wasm_stream(inner: HFByteStream) -> HFByteStream {
    use futures::SinkExt;
    use futures::channel::mpsc;

    const BUFFER_DEPTH: usize = 2;
    let (mut tx, rx) = mpsc::channel::<HFResult<bytes::Bytes>>(BUFFER_DEPTH);

    wasm_bindgen_futures::spawn_local(async move {
        let mut inner = inner;
        while let Some(item) = inner.next().await {
            let is_err = item.is_err();
            if tx.send(item).await.is_err() {
                return;
            }
            if is_err {
                return;
            }
        }
    });

    Box::new(Box::pin(rx))
}

pub(crate) fn wrap_stream_with_progress(
    stream: HFByteStream,
    progress: Option<Progress>,
    filename: String,
    total_bytes: u64,
) -> HFByteStream {
    wrap_stream_inner(stream, progress, filename, total_bytes, Box::new(|_| {}))
}

pub(crate) fn wrap_stream_with_download_progress(
    stream: HFByteStream,
    progress: Option<Progress>,
    filename: String,
    total_bytes: u64,
    download_progress: DownloadProgress,
) -> HFByteStream {
    let _ = download_progress.add_expected(total_bytes);
    let file_progress = download_progress.track_file(0);
    wrap_stream_inner(
        stream,
        progress,
        filename,
        total_bytes,
        Box::new(move |completed| {
            let _ = file_progress.advance(completed);
            file_progress.emit();
        }),
    )
}

fn wrap_stream_inner(
    stream: HFByteStream,
    progress: Option<Progress>,
    filename: String,
    total_bytes: u64,
    on_chunk: Box<dyn FnMut(u64) + Send>,
) -> HFByteStream {
    if progress.is_none() {
        return stream;
    }
    let wrapped = futures::stream::unfold(
        (stream, 0u64, false, on_chunk),
        move |(mut inner, bytes_completed, ended, mut on_chunk)| {
            let progress = progress.clone();
            let filename = filename.clone();
            async move {
                if ended {
                    return None;
                }
                match inner.next().await {
                    Some(Ok(chunk)) => {
                        let bytes_completed = bytes_completed + chunk.len() as u64;
                        on_chunk(bytes_completed);
                        progress.emit(DownloadEvent::Progress {
                            files: vec![FileProgress {
                                filename,
                                bytes_completed,
                                total_bytes,
                                status: FileStatus::InProgress,
                            }],
                        });
                        Some((Ok(chunk), (inner, bytes_completed, false, on_chunk)))
                    },
                    Some(Err(e)) => Some((Err(e), (inner, bytes_completed, true, on_chunk))),
                    None => {
                        progress.emit(DownloadEvent::Complete);
                        None
                    },
                }
            }
        },
    );
    Box::new(Box::pin(wrapped))
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::ops::Range;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

    use super::collect_bytes;
    use crate::cache::storage as cache;
    use crate::progress::{DownloadEvent, FileStatus, Progress, ProgressEvent, ProgressHandler};
    use crate::test_support::mock_hub;
    use crate::{HFClientBuilder, HFError, HFResult};

    const TEST_COMMIT: &str = "0123456789012345678901234567890123456789";
    const OLD_COMMIT: &str = "1111111111111111111111111111111111111111";
    const TEST_ETAG: &str = "etag-http";

    #[cfg(not(windows))]
    #[tokio::test]
    async fn not_modified_uses_response_commit_and_updates_ref() {
        let saw_conditional_header = Arc::new(AtomicBool::new(false));
        let endpoint = start_not_modified_server(Arc::clone(&saw_conditional_header)).await;

        let dir = tempfile::tempdir().unwrap();
        let repo_folder = "models--owner--repo";
        let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"unchanged content").unwrap();
        let lock = cache::acquire_lock(dir.path(), repo_folder, TEST_ETAG).await.unwrap();
        cache::create_pointer_symlink(&lock, dir.path(), repo_folder, OLD_COMMIT, "model.bin", TEST_ETAG, false)
            .await
            .unwrap();
        drop(lock);
        cache::write_ref(dir.path(), repo_folder, "main", OLD_COMMIT).await.unwrap();

        let client = HFClientBuilder::new().endpoint(endpoint).cache_dir(dir.path()).build().unwrap();
        let path = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .revision("main")
            .send()
            .await
            .unwrap();

        assert_eq!(path, cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin"));
        assert_eq!(std::fs::read(path).unwrap(), b"unchanged content");
        assert_eq!(cache::read_ref(dir.path(), repo_folder, "main").await.unwrap().as_deref(), Some(TEST_COMMIT));
        assert!(saw_conditional_header.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn cache_download_reuses_regular_snapshot_and_updates_ref() {
        let get_count = Arc::new(AtomicUsize::new(0));
        let endpoint = start_metadata_server(Arc::clone(&get_count)).await;

        let dir = tempfile::tempdir().unwrap();
        let snapshot = cache::snapshot_path(dir.path(), "models--owner--repo", TEST_COMMIT, "model.bin");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"cached without symlink").unwrap();

        let client = HFClientBuilder::new().endpoint(endpoint).cache_dir(dir.path()).build().unwrap();
        let path = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .revision("main")
            .send()
            .await
            .unwrap();

        assert_eq!(path, snapshot);
        assert_eq!(std::fs::read(path).unwrap(), b"cached without symlink");
        assert_eq!(get_count.load(Ordering::Relaxed), 0);

        let offline_path = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .revision("main")
            .local_files_only(true)
            .send()
            .await
            .unwrap();

        assert_eq!(offline_path, snapshot);
    }

    #[tokio::test]
    async fn sha256_revision_resolves_from_cache_without_ref_file() {
        let get_count = Arc::new(AtomicUsize::new(0));
        let endpoint = start_metadata_server(Arc::clone(&get_count)).await;
        let revision = "ab12".repeat(16);

        let dir = tempfile::tempdir().unwrap();
        let snapshot = cache::snapshot_path(dir.path(), "models--owner--repo", &revision, "model.bin");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"sha256 repo").unwrap();

        let client = HFClientBuilder::new().endpoint(endpoint).cache_dir(dir.path()).build().unwrap();
        for local_files_only in [false, true] {
            let path = client
                .model("owner", "repo")
                .download_file()
                .filename("model.bin")
                .revision(revision.as_str())
                .local_files_only(local_files_only)
                .send()
                .await
                .unwrap();
            assert_eq!(path, snapshot);
        }

        assert!(!cache::ref_path(dir.path(), "models--owner--repo", &revision).exists());
        assert_eq!(get_count.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn concurrent_cache_downloads_recheck_after_lock() {
        let get_count = Arc::new(AtomicUsize::new(0));
        let endpoint = start_metadata_server(Arc::clone(&get_count)).await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new().endpoint(endpoint).cache_dir(dir.path()).build().unwrap();

        let mut handles = Vec::new();
        for _ in 0..4 {
            let client = client.clone();
            handles.push(tokio::spawn(async move {
                client.model("owner", "repo").download_file().filename("model.bin").send().await
            }));
        }

        let mut paths = Vec::new();
        for handle in handles {
            paths.push(handle.await.unwrap().unwrap());
        }

        assert!(paths.iter().all(|path| path == &paths[0]));
        assert_eq!(std::fs::read(&paths[0]).unwrap(), b"downloaded");
        assert_eq!(get_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn relative_repo_paths_are_accepted() {
        for path in [
            "config.json",
            "onnx/model.onnx",
            "a/b/c/weights.safetensors",
            "./config.json",
            "dir/./file",
            "dir/..hidden/file..txt",
            "weights:v2/model.bin",
            ":leading-colon.txt",
        ] {
            assert!(super::ensure_relative_repo_path(path).is_ok(), "{path}");
        }
    }

    #[test]
    fn paths_that_leave_the_target_directory_are_rejected() {
        for path in [
            "",
            ".",
            "..",
            "../escape.txt",
            "a/../../escape.txt",
            "a/..",
            "/etc/passwd",
        ] {
            assert!(super::ensure_relative_repo_path(path).is_err(), "{path}");
        }
    }

    #[test]
    fn windows_style_paths_are_rejected_on_every_platform() {
        for path in [
            r"..\escape.txt",
            r"a\..\..\escape.txt",
            r"C:\escape.txt",
            "C:escape.txt",
            "a/C:escape.txt",
            "1:escape.txt",
            "::escape.txt",
            "\u{e9}:escape.txt",
            r"\escape.txt",
            r"\server\share\x",
            r"a/\server\share\x",
        ] {
            assert!(super::ensure_relative_repo_path(path).is_err(), "{path}");
        }
    }

    #[tokio::test]
    async fn download_file_rejects_traversal_before_any_request() {
        // No routes: a request would get a 404, so an InvalidParameter proves nothing was fetched.
        let (client, server) = mock_hub(&[]).await;
        let sandbox = tempfile::tempdir().unwrap();
        let local_dir = sandbox.path().join("local_dir");
        let result = client
            .model("owner", "repo")
            .download_file()
            .filename("../escape.txt")
            .local_dir(local_dir.clone())
            .send()
            .await;
        server.abort();

        assert!(
            matches!(&result, Err(HFError::InvalidParameter(msg)) if msg.contains("../escape.txt")),
            "{result:?}"
        );
        assert!(!sandbox.path().join("escape.txt").exists());
        assert!(!local_dir.exists());
    }

    fn http_file_routes(name: &str, size: usize) -> Vec<(String, String)> {
        let head = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn/{name}\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"etag-{name}\"\r\nX-Linked-Size: {size}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let body = "x".repeat(size);
        let get = format!("HTTP/1.1 200 OK\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n{body}");
        let resolve_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/{name} HTTP/1.1");
        let resolve_get = format!("GET /owner/repo/resolve/{TEST_COMMIT}/{name} HTTP/1.1");
        let cdn_get = format!("GET /cdn/{name} HTTP/1.1");
        vec![(resolve_head, head.clone()), (resolve_get, head), (cdn_get, get)]
    }

    #[tokio::test]
    async fn snapshot_http_downloads_emit_combined_aggregate_progress() {
        let listing = r#"[{"type":"file","oid":"a","size":3,"path":"config.json"},{"type":"file","oid":"b","size":4,"path":"data.txt"}]"#;
        let tree_response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{listing}",
            listing.len()
        );
        let tree_request = format!("GET /api/models/owner/repo/tree/{TEST_COMMIT}?recursive=true HTTP/1.1");
        let mut routes = vec![(tree_request, tree_response)];
        routes.extend(http_file_routes("config.json", 3));
        routes.extend(http_file_routes("data.txt", 4));
        let (hub, server) =
            mock_hub(&routes.iter().map(|(req, res)| (req.as_str(), res.as_str())).collect::<Vec<_>>()).await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(hub.endpoint())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let handler = Arc::new(RecordingProgress::default());

        client
            .model("owner", "repo")
            .snapshot_download()
            .revision(TEST_COMMIT)
            .local_dir(dir.path().to_path_buf())
            .progress(handler.clone())
            .send()
            .await
            .unwrap();
        server.abort();
        assert_eq!(std::fs::read(dir.path().join("config.json")).unwrap(), b"xxx");
        assert_eq!(std::fs::read(dir.path().join("data.txt")).unwrap(), b"xxxx");

        let events = handler.0.lock().unwrap();
        let start_count = events
            .iter()
            .filter(|event| matches!(event, ProgressEvent::Download(DownloadEvent::Start { .. })))
            .count();
        assert_eq!(start_count, 1, "snapshot should emit a single Start, got {events:?}");
        let aggregate = aggregate_progress(&events);
        assert!(!aggregate.is_empty(), "expected AggregateProgress events, got {events:?}");
        let (completed, total, transfer_completed, transfer_total) = *aggregate.last().unwrap();
        assert_eq!((completed, total), (7, 7));
        assert_eq!((transfer_completed, transfer_total), (7, 7));
        assert!(matches!(events.last(), Some(ProgressEvent::Download(DownloadEvent::Complete))));
    }

    #[tokio::test]
    async fn snapshot_download_rejects_traversal_in_the_repo_listing() {
        let listing = r#"[{"type":"file","oid":"x","size":3,"path":"config.json"},{"type":"file","oid":"y","size":3,"path":"../escape.txt"}]"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{listing}",
            listing.len()
        );
        let request = format!("GET /api/models/owner/repo/tree/{TEST_COMMIT}?recursive=true HTTP/1.1");
        let (client, server) = mock_hub(&[(request.as_str(), response.as_str())]).await;
        let sandbox = tempfile::tempdir().unwrap();
        let local_dir = sandbox.path().join("local_dir");
        let result = client
            .model("owner", "repo")
            .snapshot_download()
            .revision(TEST_COMMIT)
            .local_dir(local_dir.clone())
            .send()
            .await;
        server.abort();

        assert!(
            matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("../escape.txt")),
            "{result:?}"
        );
        assert!(!sandbox.path().join("escape.txt").exists());
    }

    #[tokio::test]
    async fn http_download_emits_aggregate_progress_with_transfer_bytes() {
        let redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn/model.bin\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Linked-Size: 10\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let (hub, server) = mock_hub(&[
            ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &redirect),
            ("GET /owner/repo/resolve/main/model.bin HTTP/1.1", &redirect),
            (
                "GET /cdn/model.bin HTTP/1.1",
                "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789",
            ),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(hub.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let handler = Arc::new(RecordingProgress::default());
        let path = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .progress(handler.clone())
            .send()
            .await
            .unwrap();
        server.abort();
        assert_eq!(std::fs::read(path).unwrap(), b"0123456789");

        let events = handler.0.lock().unwrap();
        let aggregate = aggregate_progress(&events);
        assert!(!aggregate.is_empty(), "expected AggregateProgress events, got {events:?}");
        let (completed, total, transfer_completed, transfer_total) = *aggregate.last().unwrap();
        assert_eq!((completed, total), (10, 10));
        assert_eq!((transfer_completed, transfer_total), (10, 10));
        assert!(matches!(events.last(), Some(ProgressEvent::Download(DownloadEvent::Complete))));
    }

    #[tokio::test]
    async fn cache_download_does_not_store_failed_get_body() {
        let redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn/model.bin\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Linked-Size: 10\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let (hub, server) = mock_hub(&[
            ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &redirect),
            ("GET /owner/repo/resolve/main/model.bin HTTP/1.1", &redirect),
            (
                "GET /cdn/model.bin HTTP/1.1",
                "HTTP/1.1 403 Forbidden\r\nContent-Length: 13\r\nConnection: close\r\n\r\nAccess Denied",
            ),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(hub.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let result = client.model("owner", "repo").download_file().filename("model.bin").send().await;
        server.abort();

        assert!(matches!(result, Err(HFError::Forbidden { .. })), "unexpected result: {result:?}");
        let repo_folder = "models--owner--repo";
        assert!(!cache::blob_path(dir.path(), repo_folder, TEST_ETAG).exists());
        assert!(!cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin").exists());
    }

    async fn start_metadata_server(get_count: Arc<AtomicUsize>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let get_count = Arc::clone(&get_count);
                tokio::spawn(async move {
                    let mut request = vec![0; 4096];
                    let Ok(read) = socket.read(&mut request).await else {
                        return;
                    };
                    let request = String::from_utf8_lossy(&request[..read]);
                    let is_get = request.starts_with("GET ");
                    if is_get {
                        get_count.fetch_add(1, Ordering::Relaxed);
                    }
                    let mut response = response_bytes(b"downloaded");
                    if is_get {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    } else {
                        response.truncate(response.len() - b"downloaded".len());
                    }
                    let _ = socket.write_all(&response).await;
                });
            }
        });
        format!("http://{addr}")
    }

    async fn start_not_modified_server(saw_conditional_header: Arc<AtomicBool>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut request = vec![0; 4096];
            let Ok(read) = socket.read(&mut request).await else {
                return;
            };
            let request = String::from_utf8_lossy(&request[..read]).to_ascii_lowercase();
            saw_conditional_header
                .store(request.contains(&format!("if-none-match: \"{TEST_ETAG}\"")), Ordering::Relaxed);
            let response = format!(
                "HTTP/1.1 304 Not Modified\r\n\
                 X-Repo-Commit: {TEST_COMMIT}\r\n\
                 Connection: close\r\n\
                 \r\n"
            );
            let _ = socket.write_all(response.as_bytes()).await;
        });
        format!("http://{addr}")
    }

    fn response_bytes(body: &[u8]) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\n\
             ETag: \"{TEST_ETAG}\"\r\n\
             X-Repo-Commit: {TEST_COMMIT}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            body.len()
        )
        .into_bytes()
        .into_iter()
        .chain(body.iter().copied())
        .collect()
    }

    #[tokio::test]
    async fn stream_metadata_preserves_xet_headers_on_redirects() {
        let xet_redirect = "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 42\r\nContent-Length: 123\r\nConnection: close\r\n\r\n";
        for initial_response in [
            xet_redirect,
            "HTTP/1.1 307 Temporary Redirect\r\nLocation: /renamed/repo/resolve/main/model.bin\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ] {
            let (client, server) = mock_hub(&[
                ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", initial_response),
                ("HEAD /renamed/repo/resolve/main/model.bin HTTP/1.1", xet_redirect),
                ("HEAD /cdn HTTP/1.1", "HTTP/1.1 200 OK\r\nContent-Length: 42\r\nConnection: close\r\n\r\n"),
            ])
            .await;
            let result = client
                .model("owner", "repo")
                .resolve_xet_hash_and_size("main", "model.bin")
                .await;
            server.abort();
            assert_eq!(result.unwrap(), (Some("abc123".to_string()), Some(42)));
        }
    }

    #[tokio::test]
    async fn stream_requests_xet_token_after_metadata_redirect() {
        let (client, server) = mock_hub(&[
            (
                "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
                "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 42\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ),
            ("HEAD /cdn HTTP/1.1", "HTTP/1.1 200 OK\r\nContent-Length: 42\r\nConnection: close\r\n\r\n"),
            (
                "GET /api/models/owner/repo/xet-read-token/main HTTP/1.1",
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ),
        ])
        .await;
        let result = client
            .model("owner", "repo")
            .download_file_stream()
            .filename("model.bin")
            .send()
            .await;
        server.abort();
        assert!(
            matches!(result, Err(HFError::AuthRequired { context }) if context.url.ends_with("/xet-read-token/main"))
        );
    }

    #[tokio::test]
    async fn local_dir_download_requests_xet_token_after_metadata_redirect() {
        let xet_redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let (client, server) = mock_hub(&[
            ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &xet_redirect),
            ("GET /owner/repo/resolve/main/model.bin HTTP/1.1", &xet_redirect),
            ("HEAD /cdn HTTP/1.1", "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"),
            ("GET /cdn HTTP/1.1", "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"),
            (
                "GET /api/models/owner/repo/xet-read-token/main HTTP/1.1",
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let result = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .local_dir(dir.path())
            .send()
            .await;
        server.abort();
        assert!(
            matches!(result, Err(HFError::AuthRequired { ref context }) if context.url.ends_with("/xet-read-token/main")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn local_dir_download_with_local_files_only_skips_network() {
        let (client, server) = mock_hub(&[]).await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
        let repo = client.model("owner", "repo");

        let hit = repo
            .download_file()
            .filename("config.json")
            .local_dir(dir.path())
            .local_files_only(true)
            .send()
            .await;
        let miss = repo
            .download_file()
            .filename("missing.json")
            .local_dir(dir.path())
            .local_files_only(true)
            .send()
            .await;
        server.abort();

        assert_eq!(hit.unwrap(), dir.path().join("config.json"));
        assert!(matches!(miss, Err(HFError::LocalEntryNotFound { .. })), "unexpected result: {miss:?}");
    }

    #[tokio::test]
    async fn stream_rejects_xet_file_without_linked_size() {
        let (client, server) = mock_hub(&[(
            "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
            "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )])
        .await;
        let result = client
            .model("owner", "repo")
            .download_file_stream()
            .filename("model.bin")
            .send()
            .await
            .map(|(content_length, _)| content_length);
        server.abort();
        assert!(
            matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn cache_download_reports_http_error_before_missing_xet_size() {
        let (client, server) = mock_hub(&[(
            "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
            "HTTP/1.1 500 Internal Server Error\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(client.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let result = client.model("owner", "repo").download_file().filename("model.bin").send().await;
        server.abort();
        assert!(
            matches!(&result, Err(HFError::Http { context }) if context.status == reqwest::StatusCode::INTERNAL_SERVER_ERROR),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn cache_download_returns_cached_xet_file_without_linked_size() {
        let xet_redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let (client, server) = mock_hub(&[("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &xet_redirect)]).await;
        let dir = tempfile::tempdir().unwrap();
        let snapshot = cache::snapshot_path(dir.path(), "models--owner--repo", TEST_COMMIT, "model.bin");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"cached xet content").unwrap();
        let client = HFClientBuilder::new()
            .endpoint(client.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let result = client.model("owner", "repo").download_file().filename("model.bin").send().await;
        server.abort();
        assert_eq!(result.unwrap(), snapshot);
    }

    #[tokio::test]
    async fn local_dir_download_rejects_xet_file_without_linked_size() {
        let xet_redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let (client, server) = mock_hub(&[("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &xet_redirect)]).await;
        let dir = tempfile::tempdir().unwrap();
        let result = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .local_dir(dir.path())
            .send()
            .await;
        server.abort();
        assert!(
            matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
            "unexpected result: {result:?}"
        );
    }

    fn snapshot_listing_route(paths: &[&str]) -> (String, String) {
        let entries: Vec<String> = paths
            .iter()
            .map(|path| format!(r#"{{"type":"file","oid":"x","size":2,"path":"{path}"}}"#))
            .collect();
        let listing = format!("[{}]", entries.join(","));
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{listing}",
            listing.len()
        );
        let request = format!("GET /api/models/owner/repo/tree/{TEST_COMMIT}?recursive=true HTTP/1.1");
        (request, response)
    }

    fn sizeless_xet_redirect() -> String {
        format!(
            "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
    }

    #[tokio::test]
    async fn snapshot_download_rejects_uncached_xet_file_without_linked_size() {
        let (listing_request, listing_response) = snapshot_listing_route(&["config.json", "model.bin"]);
        let config_response = format!(
            "HTTP/1.1 200 OK\r\nETag: \"etag-config\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"
        );
        let config_get_response = format!("{config_response}{{}}");
        let config_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/config.json HTTP/1.1");
        let config_get = format!("GET /owner/repo/resolve/{TEST_COMMIT}/config.json HTTP/1.1");
        let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
        let xet_redirect = sizeless_xet_redirect();
        let (hub, server) = mock_hub(&[
            (&listing_request, &listing_response),
            (&config_head, &config_response),
            (&config_get, &config_get_response),
            (&model_head, &xet_redirect),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(hub.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let result = client
            .model("owner", "repo")
            .snapshot_download()
            .revision(TEST_COMMIT)
            .send()
            .await;
        server.abort();
        assert!(
            matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn snapshot_download_reuses_cached_xet_blob_without_linked_size() {
        let (listing_request, listing_response) = snapshot_listing_route(&["model.bin"]);
        let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
        let xet_redirect = sizeless_xet_redirect();
        let (hub, server) = mock_hub(&[(&listing_request, &listing_response), (&model_head, &xet_redirect)]).await;
        let dir = tempfile::tempdir().unwrap();
        let repo_folder = "models--owner--repo";
        let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"cached xet content").unwrap();
        let client = HFClientBuilder::new()
            .endpoint(hub.endpoint())
            .cache_dir(dir.path())
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let result = client
            .model("owner", "repo")
            .snapshot_download()
            .revision(TEST_COMMIT)
            .send()
            .await;
        server.abort();
        assert!(result.is_ok(), "unexpected result: {result:?}");
        let snapshot_dir = result.unwrap();
        assert_eq!(snapshot_dir, dir.path().join(repo_folder).join("snapshots").join(TEST_COMMIT));
        assert_eq!(std::fs::read(snapshot_dir.join("model.bin")).unwrap(), b"cached xet content");
    }

    #[tokio::test]
    async fn snapshot_download_skips_existing_local_xet_file_without_linked_size() {
        let (listing_request, listing_response) = snapshot_listing_route(&["model.bin"]);
        let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
        let xet_redirect = sizeless_xet_redirect();
        let (client, server) = mock_hub(&[(&listing_request, &listing_response), (&model_head, &xet_redirect)]).await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.bin"), b"local xet content").unwrap();
        let result = client
            .model("owner", "repo")
            .snapshot_download()
            .revision(TEST_COMMIT)
            .local_dir(dir.path())
            .send()
            .await;
        server.abort();
        assert!(result.is_ok(), "unexpected result: {result:?}");
        assert_eq!(result.unwrap(), dir.path());
        assert_eq!(std::fs::read(dir.path().join("model.bin")).unwrap(), b"local xet content");
    }

    #[tokio::test]
    async fn stream_downloads_plain_http_files() {
        let (client, server) = mock_hub(&[
            (
                "HEAD /owner/repo/resolve/main/config.json HTTP/1.1",
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n",
            ),
            (
                "GET /owner/repo/resolve/main/config.json HTTP/1.1",
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            ),
        ])
        .await;
        let result = client
            .model("owner", "repo")
            .download_file_to_bytes()
            .filename("config.json")
            .send()
            .await;
        server.abort();
        assert_eq!(result.unwrap().as_ref(), b"{}");
    }

    #[tokio::test]
    async fn stream_metadata_preserves_missing_file_errors() {
        let (client, server) = mock_hub(&[]).await;
        let result = client
            .model("owner", "repo")
            .resolve_xet_hash_and_size("main", "missing.bin")
            .await;
        server.abort();
        assert!(
            matches!(result, Err(HFError::EntryNotFound { repo_id, path, .. }) if repo_id == "owner/repo" && path == "missing.bin")
        );
    }

    const FLAKY_BODY: &[u8] = b"0123456789abcdefghij";

    #[derive(Clone, Copy, PartialEq)]
    enum FlakyReply {
        Full,
        /// Cut the connection after 5 body bytes.
        Cut,
        /// Cut the connection right after the headers.
        CutBeforeBody,
        /// Send the whole file with a 200, ignoring any `Range`.
        IgnoreRange,
        /// Send a complete response holding only the first 10 bytes of the file.
        Short,
        /// Honor the `Range` but echo the whole-file `X-Linked-Size` on the 206, as some CDN
        /// edges do.
        LinkedSizeOnPartial,
    }

    fn cut_first(get: usize) -> FlakyReply {
        if get == 0 { FlakyReply::Cut } else { FlakyReply::Full }
    }

    /// Serves `FLAKY_BODY`, answering the n-th (0-based) GET as `reply(n)` says.
    /// Returns the endpoint and each GET's `Range` header.
    async fn start_flaky_file_server(reply: fn(usize) -> FlakyReply) -> (String, Arc<Mutex<Vec<Option<String>>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let get_ranges = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&get_ranges);
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                let mut socket = BufReader::new(socket);
                let mut request_line = String::new();
                if socket.read_line(&mut request_line).await.is_err() {
                    continue;
                }
                let mut range = None;
                loop {
                    let mut header = String::new();
                    match socket.read_line(&mut header).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) if header == "\r\n" => break,
                        Ok(_) => {},
                    }
                    if let Some(value) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = Some(value.trim().to_string());
                    }
                }
                let len = FLAKY_BODY.len();
                if request_line.starts_with("HEAD ") {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nETag: \"etag\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\n\
                         Content-Length: {len}\r\nConnection: close\r\n\r\n"
                    );
                    let _ = socket.get_mut().write_all(head.as_bytes()).await;
                    continue;
                }

                let reply = {
                    let mut ranges = recorded.lock().unwrap();
                    ranges.push(range.clone());
                    reply(ranges.len() - 1)
                };
                let range = range.filter(|_| reply != FlakyReply::IgnoreRange);
                let (status, extra, slice) = match range.as_deref().and_then(|range| range.split_once('-')) {
                    Some((start, end)) => {
                        let start: usize = start.parse().unwrap();
                        let end: usize = if end.is_empty() { len - 1 } else { end.parse().unwrap() };
                        let linked_size = if reply == FlakyReply::LinkedSizeOnPartial {
                            format!("X-Linked-Size: {len}\r\n")
                        } else {
                            String::new()
                        };
                        (
                            "206 Partial Content",
                            format!("Content-Range: bytes {start}-{end}/{len}\r\n{linked_size}"),
                            &FLAKY_BODY[start..=end],
                        )
                    },
                    None if reply == FlakyReply::Short => ("200 OK", String::new(), &FLAKY_BODY[..10]),
                    None => ("200 OK", String::new(), FLAKY_BODY),
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nETag: \"etag\"\r\n{extra}X-Repo-Commit: {TEST_COMMIT}\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                    slice.len()
                );
                let sent = match reply {
                    FlakyReply::Cut => &slice[..5.min(slice.len())],
                    FlakyReply::CutBeforeBody => &[][..],
                    FlakyReply::Full
                    | FlakyReply::IgnoreRange
                    | FlakyReply::Short
                    | FlakyReply::LinkedSizeOnPartial => slice,
                };
                let socket = socket.get_mut();
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(sent).await;
                let _ = socket.flush().await;
            }
        });
        (endpoint, get_ranges)
    }

    fn flaky_client_with_attempts(endpoint: &str, max_attempts: usize) -> crate::HFClient {
        HFClientBuilder::new()
            .endpoint(endpoint)
            .retry_max_attempts(max_attempts)
            .retry_base_delay(std::time::Duration::from_millis(1))
            .build()
            .unwrap()
    }

    fn flaky_client(endpoint: &str) -> crate::HFClient {
        flaky_client_with_attempts(endpoint, 3)
    }

    fn assert_ranges(get_ranges: &Mutex<Vec<Option<String>>>, expected: &[Option<&str>]) {
        let ranges = get_ranges.lock().unwrap();
        let ranges: Vec<Option<&str>> = ranges.iter().map(Option::as_deref).collect();
        assert_eq!(ranges, expected);
    }

    /// Downloads `model.bin` through `download_file_stream` when `stream`, otherwise through
    /// `download_file_to_bytes`.
    async fn download_model_bytes(
        client: &crate::HFClient,
        stream: bool,
        range: Option<Range<u64>>,
        progress: Option<Progress>,
    ) -> HFResult<bytes::Bytes> {
        let repo = client.model("owner", "repo");
        if stream {
            let (_, stream) = repo
                .download_file_stream()
                .filename("model.bin")
                .maybe_range(range)
                .maybe_progress(progress)
                .send()
                .await?;
            collect_bytes(stream).await
        } else {
            repo.download_file_to_bytes()
                .filename("model.bin")
                .maybe_range(range)
                .maybe_progress(progress)
                .send()
                .await
        }
    }

    #[tokio::test]
    async fn in_memory_downloads_resume_after_mid_body_drop() {
        for stream in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(cut_first).await;

            let bytes = download_model_bytes(&flaky_client(&endpoint), stream, None, None)
                .await
                .unwrap_or_else(|err| panic!("stream={stream}: download should resume: {err:?}"));

            assert_eq!(bytes.as_ref(), FLAKY_BODY, "stream={stream}");
            assert_ranges(&get_ranges, &[None, Some("5-")]);
        }
    }

    #[tokio::test]
    async fn ranged_in_memory_downloads_resume_within_the_range() {
        for stream in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(cut_first).await;

            let bytes = download_model_bytes(&flaky_client(&endpoint), stream, Some(2..18), None)
                .await
                .unwrap_or_else(|err| panic!("stream={stream}: download should resume: {err:?}"));

            assert_eq!(bytes.as_ref(), &FLAKY_BODY[2..18], "stream={stream}");
            assert_ranges(&get_ranges, &[Some("2-17"), Some("7-17")]);
        }
    }

    /// `X-Linked-Size` reports the whole file, so a 206 that echoes it must not override the
    /// range length: the size check would otherwise compare the range against the full file.
    #[tokio::test]
    async fn ranged_downloads_ignore_linked_size_on_partial_content() {
        for stream in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(|_| FlakyReply::LinkedSizeOnPartial).await;

            let bytes = download_model_bytes(&flaky_client(&endpoint), stream, Some(2..18), None)
                .await
                .unwrap_or_else(|err| panic!("stream={stream}: ranged download should succeed: {err:?}"));

            assert_eq!(bytes.as_ref(), &FLAKY_BODY[2..18], "stream={stream}");
            assert_ranges(&get_ranges, &[Some("2-17")]);
        }

        let (endpoint, _) = start_flaky_file_server(|_| FlakyReply::LinkedSizeOnPartial).await;
        let (content_length, stream) = flaky_client(&endpoint)
            .model("owner", "repo")
            .download_file_stream()
            .filename("model.bin")
            .range(2..18u64)
            .send()
            .await
            .unwrap();
        assert_eq!(content_length, Some(16));
        assert_eq!(collect_bytes(stream).await.unwrap().as_ref(), &FLAKY_BODY[2..18]);
    }

    /// Downloads `model.bin` into a fresh cache (`to_cache`) or local dir, returning the temp dir
    /// holding both so it outlives the result.
    async fn download_model_file(
        endpoint: &str,
        to_cache: bool,
        progress: Option<Progress>,
    ) -> (tempfile::TempDir, HFResult<PathBuf>) {
        let dir = tempfile::tempdir().unwrap();
        let client = HFClientBuilder::new()
            .endpoint(endpoint)
            .cache_dir(dir.path().join("cache"))
            .retry_max_attempts(3)
            .retry_base_delay(std::time::Duration::from_millis(1))
            .build()
            .unwrap();
        let result = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .maybe_local_dir((!to_cache).then(|| dir.path().join("local")))
            .maybe_progress(progress)
            .send()
            .await;
        (dir, result)
    }

    #[tokio::test]
    async fn file_downloads_resume_after_mid_body_drop() {
        for to_cache in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(cut_first).await;

            let (_dir, result) = download_model_file(&endpoint, to_cache, None).await;

            let path = result.unwrap_or_else(|err| panic!("to_cache={to_cache}: download should resume: {err:?}"));
            assert_eq!(std::fs::read(path).unwrap(), FLAKY_BODY, "to_cache={to_cache}");
            assert_ranges(&get_ranges, &[None, Some("5-")]);
        }
    }

    fn cut_then_ignore_range(get: usize) -> FlakyReply {
        if get == 0 {
            FlakyReply::Cut
        } else {
            FlakyReply::IgnoreRange
        }
    }

    #[tokio::test]
    async fn download_to_local_dir_starts_over_when_range_is_ignored() {
        let (endpoint, get_ranges) = start_flaky_file_server(cut_then_ignore_range).await;

        let (_dir, result) = download_model_file(&endpoint, false, None).await;

        assert_eq!(std::fs::read(result.expect("download starts over after the drop")).unwrap(), FLAKY_BODY);
        assert_ranges(&get_ranges, &[None, Some("5-")]);
    }

    #[tokio::test]
    async fn ignored_range_restarts_keep_aggregate_progress_monotonic() {
        let (endpoint, _) = start_flaky_file_server(cut_then_ignore_range).await;
        let progress = Arc::new(RecordingProgress::default());
        let bytes = flaky_client(&endpoint)
            .model("owner", "repo")
            .download_file_to_bytes()
            .filename("model.bin")
            .progress(Progress::from(Arc::clone(&progress)))
            .send()
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), FLAKY_BODY);

        let events = progress.0.lock().unwrap();
        let aggregate = aggregate_progress(&events);
        assert!(!aggregate.is_empty(), "expected aggregate progress");
        assert!(
            aggregate.windows(2).all(|pair| pair[1].0 >= pair[0].0),
            "aggregate bytes went backwards: {aggregate:?}"
        );
        let (completed, total, transfer_completed, transfer_total) = *aggregate.last().unwrap();
        assert_eq!((completed, total), (FLAKY_BODY.len() as u64, FLAKY_BODY.len() as u64));
        assert_eq!((transfer_completed, transfer_total), (FLAKY_BODY.len() as u64, FLAKY_BODY.len() as u64));
        for event in events.iter() {
            if let ProgressEvent::Download(DownloadEvent::Progress { files }) = event {
                for file in files {
                    assert!(file.bytes_completed <= file.total_bytes);
                }
            }
        }
        let per_file: Vec<u64> = events
            .iter()
            .filter_map(|event| match event {
                ProgressEvent::Download(DownloadEvent::Progress { files }) => {
                    files.first().map(|file| file.bytes_completed)
                },
                _ => None,
            })
            .collect();
        assert!(per_file.windows(2).all(|pair| pair[1] >= pair[0]), "per-file bytes went backwards: {per_file:?}");
    }

    fn aggregate_progress(events: &[ProgressEvent]) -> Vec<(u64, u64, u64, u64)> {
        events
            .iter()
            .filter_map(|event| match event {
                ProgressEvent::Download(DownloadEvent::AggregateProgress {
                    bytes_completed,
                    total_bytes,
                    transfer_bytes_completed,
                    transfer_bytes,
                    ..
                }) => Some((*bytes_completed, *total_bytes, *transfer_bytes_completed, *transfer_bytes)),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn download_to_bytes_starts_over_when_range_is_ignored() {
        let (endpoint, get_ranges) = start_flaky_file_server(cut_then_ignore_range).await;

        let bytes = flaky_client(&endpoint)
            .model("owner", "repo")
            .download_file_to_bytes()
            .filename("model.bin")
            .send()
            .await
            .expect("download starts over after the drop");

        assert_eq!(bytes.as_ref(), FLAKY_BODY);
        assert_ranges(&get_ranges, &[None, Some("5-")]);
    }

    #[tokio::test]
    async fn download_stream_fails_when_range_is_ignored() {
        let (endpoint, get_ranges) = start_flaky_file_server(cut_then_ignore_range).await;

        let result = download_model_bytes(&flaky_client(&endpoint), true, None, None).await;

        assert!(
            matches!(result, Err(HFError::MalformedResponse { .. })),
            "bytes already yielded cannot be taken back, got {result:?}"
        );
        assert_ranges(&get_ranges, &[None, Some("5-")]);
    }

    #[tokio::test]
    async fn received_bytes_reset_the_resume_budget() {
        for stream in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(|_| FlakyReply::Cut).await;

            let bytes = download_model_bytes(&flaky_client_with_attempts(&endpoint, 1), stream, None, None)
                .await
                .unwrap_or_else(|err| panic!("stream={stream}: every cut made progress: {err:?}"));

            assert_eq!(bytes.as_ref(), FLAKY_BODY, "stream={stream}");
            assert_ranges(&get_ranges, &[None, Some("5-"), Some("10-"), Some("15-")]);
        }
    }

    #[tokio::test]
    async fn resumes_without_progress_are_bounded_by_retry_attempts() {
        for stream in [false, true] {
            let (endpoint, get_ranges) = start_flaky_file_server(|_| FlakyReply::CutBeforeBody).await;

            let result = download_model_bytes(&flaky_client(&endpoint), stream, None, None).await;

            assert!(
                matches!(&result, Err(HFError::Request { source, .. }) if source.is_body() || source.is_decode()),
                "stream={stream}: expected the last GET's cut-off body error, got {result:?}"
            );
            assert_eq!(get_ranges.lock().unwrap().len(), 4, "stream={stream}: the first GET plus 3 resumes");
        }
    }

    #[tokio::test]
    async fn file_downloads_reject_size_mismatch() {
        for to_cache in [false, true] {
            let (endpoint, _) = start_flaky_file_server(|_| FlakyReply::Short).await;

            let (dir, result) = download_model_file(&endpoint, to_cache, None).await;

            assert!(
                matches!(
                    &result,
                    Err(HFError::DownloadSizeMismatch {
                        expected: 20,
                        actual: 10,
                        ..
                    })
                ),
                "to_cache={to_cache}: got {result:?}"
            );
            if to_cache {
                let blobs = dir.path().join("cache").join("models--owner--repo").join("blobs");
                let committed: Vec<_> = std::fs::read_dir(&blobs)
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name())
                    .filter(|name| !name.to_string_lossy().ends_with(".incomplete"))
                    .collect();
                assert!(committed.is_empty(), "short download must not become a blob: {committed:?}");
            }
        }
    }

    #[tokio::test]
    async fn local_write_failure_is_not_resumed() {
        let (endpoint, get_ranges) = start_flaky_file_server(|_| FlakyReply::Full).await;
        let dir = tempfile::tempdir().unwrap();
        let not_a_dir = dir.path().join("file");
        std::fs::write(&not_a_dir, b"").unwrap();

        let result = flaky_client(&endpoint)
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .local_dir(not_a_dir)
            .send()
            .await;

        assert!(matches!(result, Err(HFError::Io(_))), "got {result:?}");
        assert_eq!(get_ranges.lock().unwrap().len(), 1);
    }

    #[derive(Default)]
    struct RecordingProgress(Mutex<Vec<ProgressEvent>>);

    impl ProgressHandler for RecordingProgress {
        fn on_progress(&self, event: &ProgressEvent) {
            self.0.lock().unwrap().push(event.clone());
        }
    }

    impl RecordingProgress {
        fn count(&self, pred: impl Fn(&DownloadEvent) -> bool) -> usize {
            self.0
                .lock()
                .unwrap()
                .iter()
                .filter(|event| matches!(event, ProgressEvent::Download(event) if pred(event)))
                .count()
        }

        fn bytes_completed(&self) -> Vec<u64> {
            self.0
                .lock()
                .unwrap()
                .iter()
                .filter_map(|event| match event {
                    ProgressEvent::Download(DownloadEvent::Progress { files }) => files
                        .iter()
                        .find(|f| f.status == FileStatus::InProgress)
                        .map(|f| f.bytes_completed),
                    _ => None,
                })
                .collect()
        }

        fn assert_progress_resumes(&self) {
            let reported = self.bytes_completed();
            assert!(reported.windows(2).all(|w| w[0] < w[1]), "progress went backwards: {reported:?}");
            assert_eq!(reported.first(), Some(&5), "the cut attempt reported its bytes: {reported:?}");
            assert_eq!(reported.last(), Some(&(FLAKY_BODY.len() as u64)));
        }
    }

    fn is_file_started(event: &DownloadEvent) -> bool {
        matches!(event, DownloadEvent::Progress { files } if files.iter().any(|f| f.status == FileStatus::Started))
    }

    #[tokio::test]
    async fn resumed_downloads_report_progress_once() {
        for stream in [false, true] {
            let (endpoint, _) = start_flaky_file_server(cut_first).await;
            let progress = Arc::new(RecordingProgress::default());
            download_model_bytes(&flaky_client(&endpoint), stream, None, Some(Arc::clone(&progress).into()))
                .await
                .unwrap_or_else(|err| panic!("stream={stream}: download should resume: {err:?}"));

            assert_eq!(progress.count(|event| matches!(event, DownloadEvent::Start { .. })), 1);
            assert_eq!(progress.count(|event| matches!(event, DownloadEvent::Complete)), 1);
            progress.assert_progress_resumes();
        }

        let (endpoint, _) = start_flaky_file_server(cut_first).await;
        let progress = Arc::new(RecordingProgress::default());
        let (_dir, result) = download_model_file(&endpoint, false, Some(Arc::clone(&progress).into())).await;
        result.expect("download resumes after the drop");

        assert_eq!(progress.count(|event| matches!(event, DownloadEvent::Start { .. })), 1);
        assert_eq!(progress.count(is_file_started), 1);
        progress.assert_progress_resumes();
    }
}

#[bon]
impl<T: RepoType> HFRepository<T> {
    /// Download a single file from a repository.
    ///
    /// When `local_dir` is `Some`, the file is downloaded directly to that directory
    /// (no caching). When `local_dir` is `None`, the HF cache system is used:
    /// blobs are stored by etag and symlinked from snapshots/{commit}/{filename}.
    ///
    /// Returns the local filesystem path of the downloaded or cached file. Use
    /// [`HFRepository::download_file_stream`] or
    /// [`HFRepository::download_file_to_bytes`] when you do not want to write to
    /// disk.
    ///
    /// # Offline / cache-only lookups
    ///
    /// Set `.local_files_only(true)` to resolve strictly from the local cache
    /// without any network request — this is the replacement for the 0.x
    /// `Cache::get` API. A cache miss returns
    /// [`HFError::LocalEntryNotFound`], which is distinct from a real failure:
    /// match it to tell "not cached" apart from a genuinely missing file
    /// ([`HFError::EntryNotFound`]) or any transport error.
    ///
    /// ```no_run
    /// # #[tokio::main] async fn main() -> hf_hub::HFResult<()> {
    /// use hf_hub::HFError;
    ///
    /// let repo = hf_hub::HFClient::new()?.model("openai-community", "gpt2");
    /// match repo.download_file().filename("config.json").local_files_only(true).send().await {
    ///     Ok(path) => println!("cached at {}", path.display()),
    ///     Err(HFError::LocalEntryNotFound { .. }) => println!("not in cache"),
    ///     Err(e) => return Err(e),
    /// }
    /// # Ok(()) }
    /// ```
    ///
    /// Endpoint: `GET {endpoint}/{prefix}{repo_id}/resolve/{revision}/{filename}`.
    ///
    /// # Parameters
    ///
    /// - `filename` (required): path of the file to download within the repository.
    /// - `local_dir`: local directory to download the file into. When set, the file is saved with its repo path
    ///   structure.
    /// - `revision`: Git revision. Defaults to the main branch.
    /// - `force_download` (default `false`): re-download the file even if a cached copy exists.
    /// - `local_files_only` (default `false`): only return the file if cached locally; never make a network request.
    /// - `progress`: optional progress handler.
    #[cfg(not(target_family = "wasm"))]
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn download_file(
        &self,
        /// Path of the file to download within the repository.
        #[builder(into)]
        filename: String,
        /// Local directory to download the file into. When set, the file is saved with its repo path structure.
        #[builder(into)]
        local_dir: Option<PathBuf>,
        /// Git revision. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Re-download the file even if a cached copy exists.
        #[builder(default)]
        force_download: bool,
        /// Only return the file if cached locally; never make a network request.
        #[builder(default)]
        local_files_only: bool,
        /// Progress handler.
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<PathBuf> {
        Box::pin(self.download_file_impl(DownloadFileParams {
            filename,
            local_dir,
            revision,
            force_download,
            local_files_only,
            download_progress: DownloadProgress::new(&progress),
            progress,
            emit_start: true,
        }))
        .await
    }

    /// Download a file and return a byte stream instead of writing to disk.
    ///
    /// Returns a `(content_length, stream)` tuple. `content_length` is `Some`
    /// when the server provides a `Content-Length` header.
    ///
    /// When `range` is set, only the specified byte range is fetched.
    /// When the connection drops mid-transfer, the stream resumes from the next unread byte.
    ///
    /// # Parameters
    ///
    /// - `filename` (required): path of the file to stream within the repository.
    /// - `revision`: Git revision. Defaults to the main branch.
    /// - `range`: byte range to request, as a Rust `std::ops::Range<u64>`. The range follows standard Rust semantics —
    ///   `start` is **inclusive**, `end` is **exclusive** — so `0..1024` fetches the first 1024 bytes (offsets
    ///   `0..=1023`). Internally, this is converted to the HTTP `Range: bytes=<start>-<end-1>` header. `start` must be
    ///   strictly less than `end`; an empty or inverted range returns [`HFError::InvalidParameter`].
    /// - `progress`: optional progress handler. `Start` is emitted before the stream is returned; `Progress` is emitted
    ///   as the caller polls each chunk; `Complete` is emitted when the stream is exhausted.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn download_file_stream(
        &self,
        /// Path of the file to stream within the repository.
        #[builder(into)]
        filename: String,
        /// Git revision. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Byte range to request, as a Rust `std::ops::Range<u64>`. The range follows standard Rust semantics —
        /// `start` is **inclusive**, `end` is **exclusive** — so `0..1024` fetches the first 1024 bytes (offsets
        /// `0..=1023`). Internally, this is converted to the HTTP `Range: bytes=<start>-<end-1>` header. `start` must
        /// be strictly less than `end`; an empty or inverted range returns [`HFError::InvalidParameter`].
        range: Option<std::ops::Range<u64>>,
        /// Progress handler. `Start` is emitted before the stream is returned; `Progress` is emitted
        /// as the caller polls each chunk; `Complete` is emitted when the stream is exhausted.
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<(Option<u64>, HFByteStream)> {
        Box::pin(self.download_file_stream_impl(DownloadFileStreamParams {
            filename,
            revision,
            range,
            progress,
        }))
        .await
    }

    /// Download a file (or byte range) into memory and return the contents as [`bytes::Bytes`].
    ///
    /// This is a convenience wrapper around
    /// [`download_file_stream`](Self::download_file_stream) that collects the entire stream into
    /// a single buffer. When `range` is set, only the specified byte range is fetched.
    ///
    /// # Parameters
    ///
    /// - `filename` (required): path of the file to download within the repository.
    /// - `revision`: Git revision. Defaults to the main branch.
    /// - `range`: byte range to request, as a Rust `std::ops::Range<u64>`. The range follows standard Rust semantics —
    ///   `start` is **inclusive**, `end` is **exclusive** — so `0..1024` fetches the first 1024 bytes (offsets
    ///   `0..=1023`). Internally, this is converted to the HTTP `Range: bytes=<start>-<end-1>` header. `start` must be
    ///   strictly less than `end`; an empty or inverted range returns [`HFError::InvalidParameter`].
    /// - `progress`: optional progress handler. Emits `Start`/`Progress`/`Complete` as the underlying stream is
    ///   drained, identically to [`download_file_stream`](Self::download_file_stream).
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn download_file_to_bytes(
        &self,
        /// Path of the file to download within the repository.
        #[builder(into)]
        filename: String,
        /// Git revision. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Byte range to request, as a Rust `std::ops::Range<u64>`. The range follows standard Rust semantics —
        /// `start` is **inclusive**, `end` is **exclusive** — so `0..1024` fetches the first 1024 bytes (offsets
        /// `0..=1023`). Internally, this is converted to the HTTP `Range: bytes=<start>-<end-1>` header. `start` must
        /// be strictly less than `end`; an empty or inverted range returns [`HFError::InvalidParameter`].
        range: Option<std::ops::Range<u64>>,
        /// Progress handler. Emits `Start`/`Progress`/`Complete` as the underlying stream is
        /// drained, identically to [`HFRepository::download_file_stream`].
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<bytes::Bytes> {
        Box::pin(self.download_file_to_bytes_impl(DownloadFileStreamParams {
            filename,
            revision,
            range,
            progress,
        }))
        .await
    }

    /// Download all selected files for a resolved revision.
    ///
    /// When `local_dir` is `None`, files are stored in the HF cache, and the returned path is the
    /// cache snapshot directory for the resolved commit. When `local_dir` is `Some`, files are
    /// written directly under that directory.
    ///
    /// `allow_patterns` and `ignore_patterns` use [`globset`](https://docs.rs/globset) syntax
    /// (`*`, `?`, `**`, character classes, etc.). Both are matched against each candidate file's
    /// **repository path** — forward-slash-joined and relative to the repo root, e.g.,
    /// `tokenizer.json` or `weights/model-00001-of-00003.safetensors`.
    ///
    /// # Parameters
    ///
    /// - `revision`: Git revision. Defaults to the main branch.
    /// - `allow_patterns`: globs selecting which repository files to download. When set, only files whose repo path
    ///   matches at least one pattern are downloaded.
    /// - `ignore_patterns`: globs of repository files to skip. Matched against the same repo paths as `allow_patterns`.
    /// - `local_dir`: local directory to download into.
    /// - `force_download` (default `false`): re-download all files even if cached.
    /// - `local_files_only` (default `false`): resolve only from the local cache.
    /// - `max_workers`: maximum concurrent file downloads (default 8).
    /// - `progress`: optional progress handler.
    #[cfg(not(target_family = "wasm"))]
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn snapshot_download(
        &self,
        /// Git revision. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Globs selecting which repository files to download. When set, only files whose repo path
        /// matches at least one pattern are downloaded.
        allow_patterns: Option<Vec<String>>,
        /// Globs of repository files to skip. Matched against the same repo paths as `allow_patterns`.
        ignore_patterns: Option<Vec<String>>,
        /// Local directory to download into.
        #[builder(into)]
        local_dir: Option<PathBuf>,
        /// Re-download all files even if cached.
        #[builder(default)]
        force_download: bool,
        /// Resolve only from the local cache.
        #[builder(default)]
        local_files_only: bool,
        /// Maximum concurrent file downloads (default 8).
        max_workers: Option<usize>,
        /// Progress handler.
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<PathBuf> {
        Box::pin(self.snapshot_download_impl(SnapshotDownloadParams {
            revision,
            allow_patterns,
            ignore_patterns,
            local_dir,
            force_download,
            local_files_only,
            max_workers,
            progress,
        }))
        .await
    }
}

#[cfg(all(feature = "blocking", not(target_family = "wasm")))]
#[bon]
impl<T: RepoType> crate::blocking::HFRepositorySync<T> {
    /// Blocking counterpart of [`HFRepository::download_file`]. See the async method for
    /// parameters and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn download_file(
        &self,
        #[builder(into)] filename: String,
        #[builder(into)] local_dir: Option<PathBuf>,
        #[builder(into)] revision: Option<String>,
        #[builder(default)] force_download: bool,
        #[builder(default)] local_files_only: bool,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<PathBuf> {
        self.runtime.block_on(
            self.inner
                .download_file()
                .filename(filename)
                .maybe_local_dir(local_dir)
                .maybe_revision(revision)
                .force_download(force_download)
                .local_files_only(local_files_only)
                .maybe_progress(progress)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::download_file_to_bytes`]. See the async method for
    /// parameters and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn download_file_to_bytes(
        &self,
        #[builder(into)] filename: String,
        #[builder(into)] revision: Option<String>,
        range: Option<std::ops::Range<u64>>,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<bytes::Bytes> {
        self.runtime.block_on(
            self.inner
                .download_file_to_bytes()
                .filename(filename)
                .maybe_revision(revision)
                .maybe_range(range)
                .maybe_progress(progress)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::snapshot_download`]. See the async method for
    /// parameters and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn snapshot_download(
        &self,
        #[builder(into)] revision: Option<String>,
        allow_patterns: Option<Vec<String>>,
        ignore_patterns: Option<Vec<String>>,
        #[builder(into)] local_dir: Option<PathBuf>,
        #[builder(default)] force_download: bool,
        #[builder(default)] local_files_only: bool,
        max_workers: Option<usize>,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<PathBuf> {
        self.runtime.block_on(
            self.inner
                .snapshot_download()
                .maybe_revision(revision)
                .maybe_allow_patterns(allow_patterns)
                .maybe_ignore_patterns(ignore_patterns)
                .maybe_local_dir(local_dir)
                .force_download(force_download)
                .local_files_only(local_files_only)
                .maybe_max_workers(max_workers)
                .maybe_progress(progress)
                .send(),
        )
    }
}
