//! Inspect the local Hugging Face cache.
//!
//! [`HFClient::scan_cache`] walks the cache directory and produces an
//! [`HFCacheInfo`] tree: cached repositories, their revisions, and the
//! individual files in each revision.
//!
//! On disk, downloads are content-addressed — files in
//! `<cache>/<repo_folder>/snapshots/<commit>/<filename>` are pointers to immutable blobs in
//! `<cache>/<repo_folder>/blobs/<etag>`. Multiple revisions of the same repo
//! often share the same blob, which is why repo-level sizes are deduplicated
//! while revision-level sizes are not — see [`CachedRepoInfo::size_on_disk`]
//! and [`CachedRevisionInfo::size_on_disk`].
//! On Windows, if symlinks are unavailable, the cache tries hard links before
//! falling back to standalone files. Never modify cached files in place.
//!
//! Python `huggingface_hub` may also store Xet payloads once in a cache-wide shared-blob
//! store (`<cache>/blobs/<hash[:2]>/<hash>`), with each repo's `blobs/<etag>` a symlink into
//! it. Scans and deletions account for that layout.
//!
//! To free space, build a [`DeleteCacheStrategy`] with [`HFCacheInfo::delete_revisions`] or
//! [`HFCacheInfo::delete_files`], then [execute](DeleteCacheStrategy::execute) it.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use bon::bon;

use crate::client::HFClient;
use crate::error::HFResult;

pub mod delete;
mod shared_blobs;
pub(crate) mod storage;

pub use delete::DeleteCacheStrategy;

/// A single file in a cached revision.
///
/// `file_path` is the pointer in the `snapshots/` tree (a symlink on Unix);
/// `blob_path` is the repo's `blobs/<etag>` entry it points to. Both paths
/// refer to the same bytes.
#[derive(Debug, Clone)]
pub struct CachedFileInfo {
    /// Path of the file relative to its revision's snapshot root, including
    /// any subdirectories (e.g., `subdir/model.bin`).
    pub file_name: String,
    /// Absolute path of the pointer file inside the `snapshots/` tree.
    /// A symlink or, on Windows, a hard link or standalone file.
    pub file_path: PathBuf,
    /// Absolute path of the blob `file_path` links to, normally the repo's
    /// `blobs/<etag>`. Only the first symlink hop is followed: with the shared-blob
    /// store, `blobs/<etag>` is itself a link into `<cache>/blobs/`. Equal to
    /// `file_path` for a standalone file. Multiple
    /// revisions can point at the same blob.
    pub blob_path: PathBuf,
    /// Size of the blob in bytes.
    pub size_on_disk: u64,
    /// Last access time of the blob, from the filesystem.
    pub blob_last_accessed: SystemTime,
    /// Last modification time of the blob, from the filesystem.
    pub blob_last_modified: SystemTime,
}

/// A cached revision (commit) of a repository.
#[derive(Debug, Clone)]
pub struct CachedRevisionInfo {
    /// Full commit SHA: 40 hex characters on SHA-1 repos, 64 on SHA-256.
    pub commit_hash: String,
    /// Directory of pointer files for this revision
    /// (`<cache>/<repo_folder>/snapshots/<commit_hash>/`).
    pub snapshot_path: PathBuf,
    /// Files belonging to this revision.
    pub files: Vec<CachedFileInfo>,
    /// Sum of [`CachedFileInfo::size_on_disk`] for every file in this
    /// revision. Blobs shared with other revisions of the same repo are
    /// counted here but not in [`CachedRepoInfo::size_on_disk`].
    pub size_on_disk: u64,
    /// Refs (branches, tags, `refs/pr/<n>`, …) that point at this commit.
    /// May be empty for revisions only reachable by SHA.
    pub refs: Vec<String>,
    /// Latest blob modification time across the files in this revision, or the
    /// snapshot directory's modification time if it holds no files.
    pub last_modified: SystemTime,
}

/// A cached repository, with its revisions aggregated.
#[derive(Debug, Clone)]
pub struct CachedRepoInfo {
    /// Hub repo identifier (e.g., `gpt2`, `google/bert-base-uncased`).
    pub repo_id: String,
    /// Lowercase singular name of the repo kind (`"model"`, `"dataset"`, `"space"`, or `"kernel"`)
    /// — see [`crate::repository::RepoType::singular`].
    pub repo_type: &'static str,
    /// Absolute path of the repo's cache subfolder
    /// (`<cache>/<type>s--<owner>--<name>/`).
    pub repo_path: PathBuf,
    /// Cached revisions of this repo.
    pub revisions: Vec<CachedRevisionInfo>,
    /// Number of unique blobs stored for this repo. Two revisions sharing the
    /// same blob count once.
    pub nb_files: usize,
    /// Bytes used on disk for unique blobs, with shared blobs counted once.
    pub size_on_disk: u64,
    /// Latest blob access time across all revisions, or the repo folder's
    /// access time if it holds no blobs.
    pub last_accessed: SystemTime,
    /// Latest blob modification time across all revisions, or the repo folder's
    /// modification time if it holds no blobs.
    pub last_modified: SystemTime,
}

/// Snapshot of the local Hugging Face cache directory.
///
/// Returned by [`HFClient::scan_cache`]; aggregates every cached repository
/// found at `cache_dir` along with total disk usage and any warnings emitted
/// during scanning.
#[derive(Debug, Clone)]
pub struct HFCacheInfo {
    /// Cache directory that was scanned, with symlinks resolved.
    pub cache_dir: PathBuf,
    /// Cached repositories discovered under `cache_dir`.
    pub repos: Vec<CachedRepoInfo>,
    /// Physical size of cached blobs. A payload in the shared-blob store is counted
    /// once even when several repos reference it, and store payloads no repo
    /// references are included, so this can be smaller than the sum of
    /// [`CachedRepoInfo::size_on_disk`].
    pub size_on_disk: u64,
    /// Orphaned `<repo>/blobs/*.incomplete` files left behind by interrupted downloads.
    pub incomplete_files: Vec<CachedIncompleteFileInfo>,
    /// Entries that could not be fully scanned — for example, snapshot
    /// pointers whose blobs are missing or unreadable.
    pub warnings: Vec<CacheScanWarning>,
}

impl HFCacheInfo {
    /// Sum of [`CachedIncompleteFileInfo::size_on_disk`] across all incomplete files.
    pub fn incomplete_size_on_disk(&self) -> u64 {
        self.incomplete_files.iter().map(|file| file.size_on_disk).sum()
    }
}

/// A partial download left in a repo's `blobs/` folder.
///
/// Interrupted downloads leave `<cache>/<repo>/blobs/<etag>.incomplete` files behind. They are
/// not part of any revision, so [`HFClient::scan_cache`] reports them separately.
#[derive(Debug, Clone)]
pub struct CachedIncompleteFileInfo {
    /// Path of the `.incomplete` file.
    pub file_path: PathBuf,
    /// Size of the partially downloaded file in bytes.
    pub size_on_disk: u64,
}

/// A non-fatal problem found while scanning the cache.
///
/// The affected file is omitted from [`HFCacheInfo`]; the rest of the scan
/// continues.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum CacheScanWarning {
    /// A snapshot pointer could not be resolved to its blob, typically a
    /// broken symlink whose blob was deleted.
    #[error("Cannot resolve {}: {source}", .path.display())]
    UnresolvablePointer {
        /// Pointer path inside the `snapshots/` tree.
        path: PathBuf,
        /// Underlying I/O error.
        source: Arc<std::io::Error>,
    },
    /// A snapshot pointer resolved, but its blob's metadata could not be read.
    #[error("Cannot read blob for {}: {source}", .path.display())]
    UnreadableBlob {
        /// Pointer path inside the `snapshots/` tree.
        path: PathBuf,
        /// Underlying I/O error.
        source: Arc<std::io::Error>,
    },
}

#[bon]
impl HFClient {
    /// Scan the configured cache directory and return a summary of all cached repositories,
    /// revisions, and files.
    ///
    /// Returns [`HFError::CacheNotFound`](crate::HFError::CacheNotFound) if the cache directory
    /// does not exist and [`HFError::InvalidParameter`](crate::HFError::InvalidParameter) if it
    /// is a file. Unreadable blobs and dangling snapshot pointers are reported via
    /// [`HFCacheInfo::warnings`] rather than failing the scan.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn scan_cache(&self) -> HFResult<HFCacheInfo> {
        storage::scan_cache_dir(self.cache_dir()).await
    }
}

#[cfg(all(feature = "blocking", not(target_family = "wasm")))]
#[bon]
impl crate::blocking::HFClientSync {
    /// Blocking counterpart of [`HFClient::scan_cache`].
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn scan_cache(&self) -> HFResult<HFCacheInfo> {
        self.runtime.block_on(self.inner.scan_cache().send())
    }
}
