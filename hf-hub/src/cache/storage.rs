use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use super::{
    CacheScanWarning, CachedFileInfo, CachedIncompleteFileInfo, CachedRepoInfo, CachedRevisionInfo, HFCacheInfo,
    shared_blobs,
};
use crate::error::{HFError, HFResult};
use crate::repository::GitHashAlgorithm;

/// OS-created helper files that `huggingface_hub` skips while scanning.
const FILES_TO_IGNORE: [&str; 3] = [".DS_Store", "Thumbs.db", "desktop.ini"];

pub(crate) struct CacheLock {
    _file: File,
}

pub(crate) struct PointerResult {
    pub(crate) references_blob: bool,
}

pub(crate) async fn acquire_lock(cache_dir: &Path, repo_folder: &str, etag: &str) -> crate::error::HFResult<CacheLock> {
    let path = lock_path(cache_dir, repo_folder, etag);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path_clone = path.clone();
    let lock = tokio::time::timeout(
        std::time::Duration::from_secs(crate::constants::CACHE_LOCK_TIMEOUT_SECS),
        tokio::task::spawn_blocking(move || {
            let file = File::create(&lock_path_clone)?;
            file.lock()?;
            Ok::<_, std::io::Error>(file)
        }),
    )
    .await
    .map_err(|_| crate::error::HFError::CacheLockTimeout { path: path.clone() })?
    .map_err(|e| crate::error::HFError::Other(format!("Lock task failed: {e}")))?
    .map_err(crate::error::HFError::Io)?;
    Ok(CacheLock { _file: lock })
}

pub(crate) async fn write_ref(
    cache_dir: &Path,
    repo_folder: &str,
    revision: &str,
    commit_hash: &str,
) -> crate::error::HFResult<()> {
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let path = ref_path(cache_dir, repo_folder, revision);
    if std::fs::read_to_string(&path).is_ok_and(|existing| existing.trim() == commit_hash) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Replace the ref with a rename so a reader in another process never sees it truncated.
    let tmp_name = format!("{revision}.{}.{}.tmp", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    let tmp_path = ref_path(cache_dir, repo_folder, &tmp_name);
    std::fs::write(&tmp_path, commit_hash)
        .and_then(|()| std::fs::rename(&tmp_path, &path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp_path);
        })?;
    Ok(())
}

pub(crate) async fn read_ref(
    cache_dir: &Path,
    repo_folder: &str,
    revision: &str,
) -> crate::error::HFResult<Option<String>> {
    let path = ref_path(cache_dir, repo_folder, revision);
    match std::fs::read_to_string(&path) {
        Ok(content) => Ok(Some(content.trim().to_string()).filter(|commit_hash| !commit_hash.is_empty())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub(crate) async fn create_pointer_symlink(
    _lock: &CacheLock,
    cache_dir: &Path,
    repo_folder: &str,
    commit_hash: &str,
    filename: &str,
    etag: &str,
    new_blob: bool,
) -> crate::error::HFResult<PointerResult> {
    let pointer = snapshot_path(cache_dir, repo_folder, commit_hash, filename);
    if let Some(parent) = pointer.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let blob = blob_path(cache_dir, repo_folder, etag);
    let pointer_parent = pointer.parent().unwrap();
    let relative = pathdiff::diff_paths(&blob, pointer_parent).unwrap_or_else(|| blob.clone());
    let _ = std::fs::remove_file(&pointer);
    #[cfg(not(windows))]
    let _ = new_blob;

    #[cfg(not(windows))]
    {
        match std::os::unix::fs::symlink(&relative, &pointer) {
            Ok(()) => Ok(PointerResult { references_blob: true }),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(PointerResult { references_blob: true }),
            Err(e) => Err(e.into()),
        }
    }
    #[cfg(windows)]
    {
        match std::os::windows::fs::symlink_file(&relative, &pointer) {
            Ok(()) => Ok(PointerResult { references_blob: true }),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(PointerResult {
                references_blob: pointer.symlink_metadata()?.file_type().is_symlink(),
            }),
            Err(_) => create_pointer_without_symlink(&blob, &pointer, new_blob),
        }
    }
}

#[cfg(any(windows, test))]
fn create_pointer_without_symlink(
    blob: &Path,
    pointer: &Path,
    new_blob: bool,
) -> crate::error::HFResult<PointerResult> {
    if new_blob {
        std::fs::rename(blob, pointer)?;
    } else {
        std::fs::copy(blob, pointer)?;
    }
    Ok(PointerResult { references_blob: false })
}

pub(crate) fn is_commit_hash(revision: &str) -> bool {
    GitHashAlgorithm::from_object_id(revision).is_some()
}

/// Build the folder name for the cache layout: `<plural>--<owner>--<name>`.
///
/// `type_plural` is the API segment of the repo type — `"models"`, `"datasets"`, `"spaces"`,
/// or `"kernels"` — i.e., the value returned by [`crate::repository::RepoType::plural`].
pub(crate) fn repo_folder_name(repo_id: &str, type_plural: &str) -> String {
    std::iter::once(type_plural)
        .chain(repo_id.split('/'))
        .collect::<Vec<_>>()
        .join("--")
}

pub(crate) fn blob_path(cache_dir: &Path, repo_folder: &str, etag: &str) -> PathBuf {
    cache_dir.join(repo_folder).join("blobs").join(etag)
}

pub(crate) fn snapshot_path(cache_dir: &Path, repo_folder: &str, commit_hash: &str, filename: &str) -> PathBuf {
    cache_dir.join(repo_folder).join("snapshots").join(commit_hash).join(filename)
}

pub(crate) fn ref_path(cache_dir: &Path, repo_folder: &str, revision: &str) -> PathBuf {
    cache_dir.join(repo_folder).join("refs").join(revision)
}

pub(crate) fn lock_path(cache_dir: &Path, repo_folder: &str, etag: &str) -> PathBuf {
    cache_dir.join(".locks").join(repo_folder).join(format!("{etag}.lock"))
}

pub(crate) fn no_exist_path(cache_dir: &Path, repo_folder: &str, commit_hash: &str, filename: &str) -> PathBuf {
    cache_dir.join(repo_folder).join(".no_exist").join(commit_hash).join(filename)
}

fn parse_repo_folder_name(name: &str) -> Option<(&'static str, String)> {
    let (type_plural, rest) = name.split_once("--")?;
    let singular = match type_plural {
        "models" => "model",
        "datasets" => "dataset",
        "spaces" => "space",
        "kernels" => "kernel",
        _ => return None,
    };
    let repo_id = rest.replace("--", "/");
    Some((singular, repo_id))
}

fn read_commit_refs(repo_path: &Path) -> HashMap<String, Vec<String>> {
    let mut commit_refs: HashMap<String, Vec<String>> = HashMap::new();
    let refs_dir = repo_path.join("refs");
    let mut stack = vec![refs_dir.clone()];
    while let Some(dir) = stack.pop() {
        if let Ok(ref_entries) = std::fs::read_dir(&dir) {
            for ref_entry in ref_entries.flatten() {
                let entry_path = ref_entry.path();
                if entry_path.is_dir() {
                    stack.push(entry_path);
                } else if entry_path.is_file()
                    && !is_ignored_file(&ref_entry.file_name())
                    && let Ok(content) = std::fs::read_to_string(&entry_path)
                {
                    let commit = content.trim().to_string();
                    let name = entry_path
                        .strip_prefix(&refs_dir)
                        .map(|p| p.to_string_lossy().to_string())
                        .unwrap_or_else(|_| ref_entry.file_name().to_string_lossy().to_string());
                    commit_refs.entry(commit).or_default().push(name);
                }
            }
        }
    }
    commit_refs
}

struct BlobInfo {
    blob_path: PathBuf,
    size: u64,
    accessed: SystemTime,
    modified: SystemTime,
}

fn is_ignored_file(name: &std::ffi::OsStr) -> bool {
    FILES_TO_IGNORE.iter().any(|ignored| name == *ignored)
}

/// Like Python, `blob_path` is the pointer's first symlink hop (normally the repo's
/// `blobs/<etag>`), not the fully resolved path: with the shared-blob store, that hop is
/// itself a symlink into `<cache>/blobs/`, and deletion must unlink it rather than the
/// shared payload. A pointer that is not a symlink (a copy on Windows) is its own blob.
fn resolve_blob_info(file_path: &Path) -> Result<BlobInfo, CacheScanWarning> {
    let unresolvable = |e: std::io::Error| CacheScanWarning::UnresolvablePointer {
        path: file_path.to_path_buf(),
        source: Arc::new(e),
    };
    let is_symlink = std::fs::symlink_metadata(file_path)
        .map_err(unresolvable)?
        .file_type()
        .is_symlink();
    let blob_path = if is_symlink {
        let target = std::fs::read_link(file_path).map_err(unresolvable)?;
        let parent = file_path.parent().unwrap_or(Path::new(""));
        shared_blobs::normalize(&parent.join(target))
    } else {
        file_path.to_path_buf()
    };
    let meta = std::fs::metadata(&blob_path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            unresolvable(e)
        } else {
            CacheScanWarning::UnreadableBlob {
                path: file_path.to_path_buf(),
                source: Arc::new(e),
            }
        }
    })?;
    Ok(BlobInfo {
        blob_path,
        size: meta.len(),
        accessed: meta.accessed().unwrap_or(SystemTime::UNIX_EPOCH),
        modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
    })
}

fn scan_snapshot(snap_path: &Path, warnings: &mut Vec<CacheScanWarning>) -> Vec<CachedFileInfo> {
    let mut files = Vec::new();
    let mut stack = vec![snap_path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(dir_entries) = std::fs::read_dir(&dir) {
            for file_entry in dir_entries.flatten() {
                let file_path = file_entry.path();
                if file_path.is_dir() {
                    stack.push(file_path);
                    continue;
                }

                let file_name = file_path
                    .strip_prefix(snap_path)
                    .unwrap_or(&file_path)
                    .to_string_lossy()
                    .to_string();

                let blob = match resolve_blob_info(&file_path) {
                    Ok(b) => b,
                    Err(warning) => {
                        warnings.push(warning);
                        continue;
                    },
                };

                files.push(CachedFileInfo {
                    file_name,
                    file_path: file_path.clone(),
                    blob_path: blob.blob_path,
                    size_on_disk: blob.size,
                    blob_last_accessed: blob.accessed,
                    blob_last_modified: blob.modified,
                });
            }
        }
    }
    files
}

/// Orphaned `<cache>/*/blobs/*.incomplete` files left by interrupted downloads.
fn scan_incomplete_files(cache_dir: &Path) -> Vec<CachedIncompleteFileInfo> {
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let Ok(blobs) = std::fs::read_dir(entry.path().join("blobs")) else {
            continue;
        };
        for blob in blobs.flatten() {
            let file_path = blob.path();
            if file_path.extension().is_none_or(|ext| ext != "incomplete") {
                continue;
            }
            if let Ok(meta) = std::fs::metadata(&file_path) {
                files.push(CachedIncompleteFileInfo {
                    file_path,
                    size_on_disk: meta.len(),
                });
            }
        }
    }
    files
}

pub(crate) async fn scan_cache_dir(cache_dir: &Path) -> HFResult<HFCacheInfo> {
    let cache_dir = cache_dir.to_path_buf();
    tokio::task::spawn_blocking(move || scan_cache_dir_blocking(&cache_dir))
        .await
        .map_err(|e| HFError::Other(format!("Cache scan task failed: {e}")))?
}

/// Rewrite `\\?\UNC\server\share\...` (left verbatim by `dunce`) as `\\server\share\...`,
/// matching Python's `Path.resolve()`.
fn strip_verbatim_unc_prefix(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\UNC\")) {
        Some(rest) => PathBuf::from(format!(r"\\{rest}")),
        None => path,
    }
}

fn scan_cache_dir_blocking(cache_dir: &Path) -> HFResult<HFCacheInfo> {
    let cache_dir = match dunce::canonicalize(cache_dir) {
        Ok(resolved) => strip_verbatim_unc_prefix(resolved),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(HFError::CacheNotFound {
                cache_dir: cache_dir.to_path_buf(),
            });
        },
        Err(e) => return Err(e.into()),
    };
    if cache_dir.is_file() {
        return Err(HFError::InvalidParameter(format!(
            "Scan cache expects a directory but found a file: {}",
            cache_dir.display()
        )));
    }
    let cache_dir = cache_dir.as_path();

    let mut repos = Vec::new();
    let mut warnings = Vec::new();

    for entry in std::fs::read_dir(cache_dir)? {
        let entry = entry?;
        let folder_name = entry.file_name().to_string_lossy().to_string();
        let (repo_type, repo_id) = match parse_repo_folder_name(&folder_name) {
            Some(v) => v,
            None => continue,
        };

        let repo_path = entry.path();
        let commit_refs = read_commit_refs(&repo_path);

        let mut revisions = Vec::new();
        let mut repo_last_accessed = SystemTime::UNIX_EPOCH;
        let mut repo_last_modified = SystemTime::UNIX_EPOCH;

        let snapshots_dir = repo_path.join("snapshots");
        if let Ok(snap_entries) = std::fs::read_dir(&snapshots_dir) {
            for snap_entry in snap_entries.flatten() {
                let snap_path = snap_entry.path();
                if is_ignored_file(&snap_entry.file_name()) || !snap_path.is_dir() {
                    continue;
                }

                let commit_hash = snap_entry.file_name().to_string_lossy().to_string();
                let files = scan_snapshot(&snap_path, &mut warnings);

                let rev_size: u64 = files.iter().map(|f| f.size_on_disk).sum();
                let rev_last_modified = files.iter().map(|f| f.blob_last_modified).max().unwrap_or_else(|| {
                    std::fs::metadata(&snap_path)
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH)
                });

                for f in &files {
                    if f.blob_last_accessed > repo_last_accessed {
                        repo_last_accessed = f.blob_last_accessed;
                    }
                    if f.blob_last_modified > repo_last_modified {
                        repo_last_modified = f.blob_last_modified;
                    }
                }

                let refs = commit_refs.get(&commit_hash).cloned().unwrap_or_default();

                revisions.push(CachedRevisionInfo {
                    commit_hash,
                    snapshot_path: snap_path,
                    files,
                    size_on_disk: rev_size,
                    refs,
                    last_modified: rev_last_modified,
                });
            }
        }

        let mut unique_blobs: HashMap<PathBuf, u64> = HashMap::new();
        for rev in &revisions {
            for f in &rev.files {
                unique_blobs.entry(f.blob_path.clone()).or_insert(f.size_on_disk);
            }
        }
        let repo_size: u64 = unique_blobs.values().sum();
        if unique_blobs.is_empty()
            && let Ok(meta) = std::fs::metadata(&repo_path)
        {
            repo_last_accessed = meta.accessed().unwrap_or(SystemTime::UNIX_EPOCH);
            repo_last_modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        }

        repos.push(CachedRepoInfo {
            repo_id,
            repo_type,
            repo_path,
            revisions,
            nb_files: unique_blobs.len(),
            size_on_disk: repo_size,
            last_accessed: repo_last_accessed,
            last_modified: repo_last_modified,
        });
    }

    // Per-repo sizes stay logical. The cache-wide total counts each shared payload once,
    // including store payloads no repo references anymore.
    let store_marked = shared_blobs::is_marked(cache_dir);
    let mut physical_blobs: HashMap<PathBuf, u64> = HashMap::new();
    for file in repos.iter().flat_map(|r| &r.revisions).flat_map(|rev| &rev.files) {
        if !store_marked || shared_blobs::target(&file.blob_path, cache_dir).is_none() {
            physical_blobs.insert(file.blob_path.clone(), file.size_on_disk);
        }
    }
    for store_path in shared_blobs::store_blob_paths(cache_dir) {
        if let Ok(meta) = std::fs::metadata(&store_path) {
            physical_blobs.insert(store_path, meta.len());
        }
    }

    Ok(HFCacheInfo {
        cache_dir: cache_dir.to_path_buf(),
        repos,
        size_on_disk: physical_blobs.values().sum(),
        incomplete_files: scan_incomplete_files(cache_dir),
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::SystemTime;

    use super::{
        acquire_lock, blob_path, create_pointer_symlink, create_pointer_without_symlink, is_commit_hash, lock_path,
        no_exist_path, parse_repo_folder_name, read_commit_refs, read_ref, ref_path, repo_folder_name, scan_cache_dir,
        snapshot_path, strip_verbatim_unc_prefix, write_ref,
    };
    use crate::cache::CacheScanWarning;
    use crate::error::HFError;

    #[test]
    fn test_strip_verbatim_unc_prefix() {
        assert_eq!(
            strip_verbatim_unc_prefix(PathBuf::from(r"\\?\UNC\server\share\cache")),
            PathBuf::from(r"\\server\share\cache")
        );
        assert_eq!(strip_verbatim_unc_prefix(PathBuf::from(r"\\?\C:\cache")), PathBuf::from(r"\\?\C:\cache"));
        assert_eq!(strip_verbatim_unc_prefix(PathBuf::from("/var/cache")), PathBuf::from("/var/cache"));
    }

    #[test]
    fn test_repo_folder_name_model_with_org() {
        assert_eq!(repo_folder_name("google/bert-base-uncased", "models"), "models--google--bert-base-uncased");
    }

    #[test]
    fn test_repo_folder_name_model_no_org() {
        assert_eq!(repo_folder_name("gpt2", "models"), "models--gpt2");
    }

    #[test]
    fn test_repo_folder_name_dataset() {
        assert_eq!(repo_folder_name("rajpurkar/squad", "datasets"), "datasets--rajpurkar--squad");
    }

    #[test]
    fn test_repo_folder_name_space() {
        assert_eq!(repo_folder_name("dalle-mini/dalle-mini", "spaces"), "spaces--dalle-mini--dalle-mini");
    }

    #[test]
    fn test_blob_path() {
        let cache = Path::new("/home/user/.cache/huggingface/hub");
        assert_eq!(
            blob_path(cache, "models--gpt2", "abc123"),
            PathBuf::from("/home/user/.cache/huggingface/hub/models--gpt2/blobs/abc123")
        );
    }

    #[test]
    fn test_snapshot_path() {
        assert_eq!(
            snapshot_path(Path::new("/cache"), "models--gpt2", "aaa111", "config.json"),
            PathBuf::from("/cache/models--gpt2/snapshots/aaa111/config.json")
        );
    }

    #[test]
    fn test_snapshot_path_nested_file() {
        assert_eq!(
            snapshot_path(Path::new("/cache"), "models--gpt2", "aaa111", "subdir/model.bin"),
            PathBuf::from("/cache/models--gpt2/snapshots/aaa111/subdir/model.bin")
        );
    }

    #[test]
    fn test_ref_path() {
        assert_eq!(
            ref_path(Path::new("/cache"), "models--gpt2", "main"),
            PathBuf::from("/cache/models--gpt2/refs/main")
        );
    }

    #[test]
    fn test_ref_path_pr() {
        assert_eq!(
            ref_path(Path::new("/cache"), "models--gpt2", "refs/pr/1"),
            PathBuf::from("/cache/models--gpt2/refs/refs/pr/1")
        );
    }

    #[test]
    fn test_lock_path() {
        assert_eq!(
            lock_path(Path::new("/cache"), "models--gpt2", "abc123"),
            PathBuf::from("/cache/.locks/models--gpt2/abc123.lock")
        );
    }

    #[test]
    fn test_no_exist_path() {
        assert_eq!(
            no_exist_path(Path::new("/cache"), "models--gpt2", "aaa111", "missing.json"),
            PathBuf::from("/cache/models--gpt2/.no_exist/aaa111/missing.json")
        );
    }

    #[tokio::test]
    async fn test_write_and_read_ref() {
        let dir = tempfile::tempdir().unwrap();
        write_ref(dir.path(), "models--gpt2", "main", "abc123def456abc123def456abc123def456abcd")
            .await
            .unwrap();
        let hash = read_ref(dir.path(), "models--gpt2", "main").await.unwrap();
        assert_eq!(hash, Some("abc123def456abc123def456abc123def456abcd".to_string()));
    }

    #[tokio::test]
    async fn test_read_ref_missing() {
        let dir = tempfile::tempdir().unwrap();
        let hash = read_ref(dir.path(), "models--gpt2", "main").await.unwrap();
        assert_eq!(hash, None);
    }

    #[tokio::test]
    async fn test_read_ref_empty_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = ref_path(dir.path(), "models--gpt2", "main");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, " \n").unwrap();
        assert_eq!(read_ref(dir.path(), "models--gpt2", "main").await.unwrap(), None);
    }

    #[tokio::test]
    async fn test_write_ref_skips_unchanged_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = ref_path(dir.path(), "models--gpt2", "main");
        let modified = || std::fs::metadata(&path).unwrap().modified().unwrap();
        write_ref(dir.path(), "models--gpt2", "main", "abc123def456abc123def456abc123def456abcd")
            .await
            .unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH)
            .unwrap();

        write_ref(dir.path(), "models--gpt2", "main", "abc123def456abc123def456abc123def456abcd")
            .await
            .unwrap();
        assert_eq!(modified(), SystemTime::UNIX_EPOCH);

        write_ref(dir.path(), "models--gpt2", "main", "0123456789012345678901234567890123456789")
            .await
            .unwrap();
        assert_ne!(modified(), SystemTime::UNIX_EPOCH);
        assert_eq!(
            read_ref(dir.path(), "models--gpt2", "main").await.unwrap().as_deref(),
            Some("0123456789012345678901234567890123456789")
        );
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn test_read_ref_concurrent_with_write_ref() {
        let commits = [
            "abc123def456abc123def456abc123def456abcd",
            "0123456789012345678901234567890123456789",
        ];
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        futures::executor::block_on(write_ref(cache, "models--gpt2", "main", commits[0])).unwrap();
        let writing = AtomicBool::new(true);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while writing.load(Ordering::Relaxed) {
                        let hash = futures::executor::block_on(read_ref(cache, "models--gpt2", "main")).unwrap();
                        assert!(matches!(hash.as_deref(), Some(commit) if commits.contains(&commit)), "read {hash:?}");
                    }
                });
            }
            let written =
                commits.iter().cycle().take(2000).try_for_each(|commit| {
                    futures::executor::block_on(write_ref(cache, "models--gpt2", "main", commit))
                });
            writing.store(false, Ordering::Relaxed);
            written.unwrap();
        });
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn test_create_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let blob = blob_path(cache, "models--gpt2", "abc123");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"file content").unwrap();
        let lock = acquire_lock(cache, "models--gpt2", "abc123").await.unwrap();
        create_pointer_symlink(&lock, cache, "models--gpt2", "def456", "config.json", "abc123", false)
            .await
            .unwrap();
        let pointer = snapshot_path(cache, "models--gpt2", "def456", "config.json");
        assert!(pointer.exists());
        assert!(pointer.symlink_metadata().unwrap().file_type().is_symlink());
        let content = std::fs::read_to_string(&pointer).unwrap();
        assert_eq!(content, "file content");
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn test_create_symlink_nested_file() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let blob = blob_path(cache, "models--gpt2", "abc123");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"nested content").unwrap();
        let lock = acquire_lock(cache, "models--gpt2", "abc123").await.unwrap();
        create_pointer_symlink(&lock, cache, "models--gpt2", "def456", "subdir/model.bin", "abc123", false)
            .await
            .unwrap();
        let pointer = snapshot_path(cache, "models--gpt2", "def456", "subdir/model.bin");
        assert!(pointer.exists());
        assert!(pointer.symlink_metadata().unwrap().file_type().is_symlink());
        let target = std::fs::read_link(&pointer).unwrap();
        assert!(target.to_string_lossy().contains("blobs"));
        let content = std::fs::read_to_string(&pointer).unwrap();
        assert_eq!(content, "nested content");
    }

    #[test]
    fn pointer_fallback_copies_existing_blob() {
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("blobs").join("abc123");
        let pointer = dir.path().join("snapshots").join("def456").join("model.bin");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"cached content").unwrap();

        let result = create_pointer_without_symlink(&blob, &pointer, false).unwrap();

        assert!(!result.references_blob);
        assert_eq!(std::fs::read(&blob).unwrap(), b"cached content");
        assert_eq!(std::fs::read(&pointer).unwrap(), b"cached content");
    }

    #[test]
    fn pointer_fallback_moves_new_blob() {
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("models--gpt2").join("blobs").join("abc123");
        let pointer = dir
            .path()
            .join("models--gpt2")
            .join("snapshots")
            .join("def456")
            .join("model.bin");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"new content").unwrap();

        let result = create_pointer_without_symlink(&blob, &pointer, true).unwrap();

        assert!(!result.references_blob);
        assert!(!blob.exists());
        assert_eq!(std::fs::read(&pointer).unwrap(), b"new content");
    }

    #[test]
    fn test_is_commit_hash() {
        assert!(is_commit_hash("abc123def456abc123def456abc123def456abcd"));
        assert!(!is_commit_hash("main"));
        assert!(!is_commit_hash("abc123"));
        assert!(!is_commit_hash("xyz123def456abc123def456abc123def456abcd"));
        assert!(is_commit_hash(&"ab12".repeat(16)));
        assert!(!is_commit_hash(&"ab12".repeat(15)));
        assert!(!is_commit_hash(&"xy12".repeat(16)));
    }

    #[tokio::test]
    async fn test_acquire_and_release_lock() {
        let dir = tempfile::tempdir().unwrap();
        let lock = acquire_lock(dir.path(), "models--gpt2", "abc123").await.unwrap();
        let lock_file_path = lock_path(dir.path(), "models--gpt2", "abc123");
        assert!(lock_file_path.exists());
        drop(lock);
    }

    #[test]
    fn test_parse_repo_folder_name_model() {
        assert_eq!(parse_repo_folder_name("models--gpt2"), Some(("model", "gpt2".to_string())));
    }

    #[test]
    fn test_parse_repo_folder_name_model_with_org() {
        assert_eq!(parse_repo_folder_name("models--google--bert"), Some(("model", "google/bert".to_string())));
    }

    #[test]
    fn test_parse_repo_folder_name_dataset() {
        assert_eq!(parse_repo_folder_name("datasets--squad"), Some(("dataset", "squad".to_string())));
    }

    #[test]
    fn test_parse_repo_folder_name_invalid() {
        assert_eq!(parse_repo_folder_name(".locks"), None);
    }

    #[tokio::test]
    async fn test_scan_cache_empty() {
        let dir = tempfile::tempdir().unwrap();
        let result = scan_cache_dir(dir.path()).await.unwrap();
        assert_eq!(result.repos.len(), 0);
        assert_eq!(result.size_on_disk, 0);
    }

    #[tokio::test]
    async fn test_scan_cache_nonexistent_dir() {
        let dir = tempfile::tempdir().unwrap();
        let nonexistent = dir.path().join("does_not_exist");
        let err = scan_cache_dir(&nonexistent).await.unwrap_err();
        assert!(matches!(err, HFError::CacheNotFound { cache_dir } if cache_dir == nonexistent));
    }

    #[tokio::test]
    async fn test_scan_cache_file_instead_of_dir() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("not_a_dir");
        std::fs::write(&file, b"").unwrap();
        let err = scan_cache_dir(&file).await.unwrap_err();
        assert!(matches!(err, HFError::InvalidParameter(_)));
    }

    #[test]
    fn test_read_commit_refs_skips_os_helper_files() {
        let dir = tempfile::tempdir().unwrap();
        let repo_path = dir.path().join("models--gpt2");
        let refs_dir = repo_path.join("refs");
        std::fs::create_dir_all(&refs_dir).unwrap();
        std::fs::write(refs_dir.join("main"), "commit1").unwrap();
        std::fs::write(refs_dir.join(".DS_Store"), "junk").unwrap();

        let refs = read_commit_refs(&repo_path);
        assert_eq!(refs.len(), 1);
        assert!(refs.contains_key("commit1"));
    }

    #[tokio::test]
    async fn test_scan_cache_reports_incomplete_files() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("models--gpt2").join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("abc.incomplete"), b"1234").unwrap();
        std::fs::write(blobs.join("def"), b"done").unwrap();

        let result = scan_cache_dir(dir.path()).await.unwrap();
        let expected = dunce::canonicalize(&blobs).unwrap().join("abc.incomplete");
        assert_eq!(result.incomplete_files.len(), 1);
        assert_eq!(result.incomplete_files[0].file_path, expected);
        assert_eq!(result.incomplete_size_on_disk(), 4);
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn test_scan_cache_with_repo() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let repo_folder = "models--gpt2";
        let blob_dir = cache.join(repo_folder).join("blobs");
        std::fs::create_dir_all(&blob_dir).unwrap();
        std::fs::write(blob_dir.join("abc123"), b"hello world").unwrap();

        let snap_dir = cache.join(repo_folder).join("snapshots").join("commit1");
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::os::unix::fs::symlink("../../blobs/abc123", snap_dir.join("file.txt")).unwrap();

        let refs_dir = cache.join(repo_folder).join("refs");
        std::fs::create_dir_all(&refs_dir).unwrap();
        std::fs::write(refs_dir.join("main"), "commit1").unwrap();

        let result = scan_cache_dir(cache).await.unwrap();
        assert_eq!(result.repos.len(), 1);
        assert_eq!(result.repos[0].repo_id, "gpt2");
        assert_eq!(result.repos[0].repo_type, "model");
        assert_eq!(result.repos[0].revisions.len(), 1);
        assert_eq!(result.repos[0].revisions[0].refs, vec!["main"]);
        assert_eq!(result.repos[0].revisions[0].files.len(), 1);
        assert_eq!(result.repos[0].revisions[0].size_on_disk, 11);
        assert_eq!(result.repos[0].size_on_disk, 11);
        assert_eq!(result.size_on_disk, 11);
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn test_read_commit_refs_nested() {
        let dir = tempfile::tempdir().unwrap();
        let repo_path = dir.path().join("models--gpt2");
        let refs_dir = repo_path.join("refs");

        // Create a regular ref
        std::fs::create_dir_all(&refs_dir).unwrap();
        std::fs::write(refs_dir.join("main"), "commit1").unwrap();

        // Create a nested PR ref
        let pr_dir = refs_dir.join("refs").join("pr");
        std::fs::create_dir_all(&pr_dir).unwrap();
        std::fs::write(pr_dir.join("1"), "commit2").unwrap();

        let refs = read_commit_refs(&repo_path);
        assert_eq!(refs.get("commit1").unwrap(), &vec!["main".to_string()]);
        assert_eq!(refs.get("commit2").unwrap(), &vec!["refs/pr/1".to_string()]);
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn test_scan_cache_deduplicates_blob_sizes() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let repo_folder = "models--gpt2";

        let blob_dir = cache.join(repo_folder).join("blobs");
        std::fs::create_dir_all(&blob_dir).unwrap();
        let blob_content = vec![0u8; 100];
        std::fs::write(blob_dir.join("shared_blob"), &blob_content).unwrap();

        let snap1 = cache.join(repo_folder).join("snapshots").join("commit1");
        let snap2 = cache.join(repo_folder).join("snapshots").join("commit2");
        std::fs::create_dir_all(&snap1).unwrap();
        std::fs::create_dir_all(&snap2).unwrap();
        std::os::unix::fs::symlink("../../blobs/shared_blob", snap1.join("file.txt")).unwrap();
        std::os::unix::fs::symlink("../../blobs/shared_blob", snap2.join("file.txt")).unwrap();

        let result = scan_cache_dir(cache).await.unwrap();
        assert_eq!(result.repos.len(), 1);
        let rev_sizes: Vec<u64> = result.repos[0].revisions.iter().map(|r| r.size_on_disk).collect();
        assert!(rev_sizes.iter().all(|&s| s == 100));
        assert_eq!(result.repos[0].size_on_disk, 100);
        assert_eq!(result.size_on_disk, 100);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_scan_broken_pointer_warns() {
        let dir = tempfile::tempdir().unwrap();
        let cache = std::fs::canonicalize(dir.path()).unwrap();
        let snap = cache.join("models--org--repo/snapshots/abc123");
        std::fs::create_dir_all(&snap).unwrap();
        let pointer = snap.join("model.bin");
        std::os::unix::fs::symlink("../../blobs/missing", &pointer).unwrap();

        let result = scan_cache_dir(&cache).await.unwrap();

        assert!(result.repos[0].revisions[0].files.is_empty());
        assert!(matches!(
            result.warnings.as_slice(),
            [CacheScanWarning::UnresolvablePointer { path, .. }] if *path == pointer
        ));
    }
}
