use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use super::{
    CacheScanWarning, CachedFileInfo, CachedIncompleteFileInfo, CachedRepoInfo, CachedRevisionInfo, HFCacheInfo,
    shared_blobs,
};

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
    let path = ref_path(cache_dir, repo_folder, revision);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, commit_hash)?;
    Ok(())
}

pub(crate) async fn read_ref(
    cache_dir: &Path,
    repo_folder: &str,
    revision: &str,
) -> crate::error::HFResult<Option<String>> {
    let path = ref_path(cache_dir, repo_folder, revision);
    match std::fs::read_to_string(&path) {
        Ok(content) => Ok(Some(content.trim().to_string())),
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
    revision.len() == 40 && revision.chars().all(|c| c.is_ascii_hexdigit())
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

/// OS-created helper files that `huggingface_hub` skips while scanning.
const FILES_TO_IGNORE: [&str; 3] = [".DS_Store", "Thumbs.db", "desktop.ini"];

fn is_ignored_file(name: &std::ffi::OsStr) -> bool {
    FILES_TO_IGNORE.iter().any(|ignored| name == *ignored)
}

fn scan_incomplete_files(blobs_dir: &Path, out: &mut Vec<CachedIncompleteFileInfo>) {
    let Ok(entries) = std::fs::read_dir(blobs_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file_path = entry.path();
        if file_path.extension().is_none_or(|ext| ext != "incomplete") {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&file_path) {
            out.push(CachedIncompleteFileInfo {
                file_path,
                size_on_disk: meta.len(),
            });
        }
    }
}

struct BlobInfo {
    /// Canonical location of the content, for counting physical size once.
    physical_path: PathBuf,
    blob_path: PathBuf,
    size: u64,
    accessed: SystemTime,
    modified: SystemTime,
}

/// A pointer into the shared-blob store reports its repo-level `blobs/<etag>` link as the
/// blob path, as Python does, rather than the store payload. `store` pairs the canonical
/// store directory with the repo's canonical `blobs/` directory.
fn resolve_blob_info(file_path: &Path, store: Option<(&Path, &Path)>) -> Result<BlobInfo, CacheScanWarning> {
    let resolved = std::fs::canonicalize(file_path).map_err(|e| CacheScanWarning::UnresolvablePointer {
        path: file_path.to_path_buf(),
        source: Arc::new(e),
    })?;
    let meta = std::fs::metadata(&resolved).map_err(|e| CacheScanWarning::UnreadableBlob {
        path: file_path.to_path_buf(),
        source: Arc::new(e),
    })?;
    let shared_link = store
        .filter(|(store, _)| resolved.starts_with(store))
        .and_then(|(store, repo_blobs)| shared_blobs::repo_link_for_pointer(store, repo_blobs, file_path))
        .map(|(link, _)| link);
    Ok(BlobInfo {
        blob_path: shared_link.unwrap_or_else(|| resolved.clone()),
        physical_path: resolved,
        size: meta.len(),
        accessed: meta.accessed().unwrap_or(SystemTime::UNIX_EPOCH),
        modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
    })
}

fn scan_snapshot(
    snap_path: &Path,
    store: Option<(&Path, &Path)>,
    physical_blobs: &mut HashMap<PathBuf, u64>,
    warnings: &mut Vec<CacheScanWarning>,
) -> Vec<CachedFileInfo> {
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

                let blob = match resolve_blob_info(&file_path, store) {
                    Ok(b) => b,
                    Err(warning) => {
                        warnings.push(warning);
                        continue;
                    },
                };

                // Store payloads are counted once from the store itself.
                if !store.is_some_and(|(store, _)| blob.physical_path.starts_with(store)) {
                    physical_blobs.insert(blob.physical_path, blob.size);
                }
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

pub(crate) async fn scan_cache_dir(cache_dir: &Path) -> crate::error::HFResult<HFCacheInfo> {
    let cache_dir = cache_dir.to_path_buf();
    tokio::task::spawn_blocking(move || scan_cache_dir_blocking(&cache_dir))
        .await
        .map_err(|e| crate::error::HFError::Other(format!("Cache scan task failed: {e}")))?
}

fn scan_cache_dir_blocking(cache_dir: &Path) -> crate::error::HFResult<HFCacheInfo> {
    let mut repos = Vec::new();
    let mut warnings = Vec::new();
    let store = shared_blobs::store_dir(cache_dir);
    let mut physical_blobs = HashMap::new();
    let mut repos_size_sum: u64 = 0;
    let mut incomplete_files = Vec::new();

    let entries = match std::fs::read_dir(cache_dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(HFCacheInfo {
                cache_dir: cache_dir.to_path_buf(),
                repos: vec![],
                size_on_disk: 0,
                incomplete_files: vec![],
                warnings: vec![],
            });
        },
        Err(e) => return Err(e.into()),
    };

    for entry in entries {
        let entry = entry?;
        let folder_name = entry.file_name().to_string_lossy().to_string();
        let (repo_type, repo_id) = match parse_repo_folder_name(&folder_name) {
            Some(v) => v,
            None => continue,
        };

        let repo_path = entry.path();
        scan_incomplete_files(&repo_path.join("blobs"), &mut incomplete_files);
        let commit_refs = read_commit_refs(&repo_path);
        let repo_blobs_dir = std::fs::canonicalize(repo_path.join("blobs")).ok();
        let repo_store = store.as_deref().zip(repo_blobs_dir.as_deref());

        let mut revisions = Vec::new();
        let mut repo_last_accessed = SystemTime::UNIX_EPOCH;
        let mut repo_last_modified = SystemTime::UNIX_EPOCH;

        let snapshots_dir = repo_path.join("snapshots");
        if let Ok(snap_entries) = std::fs::read_dir(&snapshots_dir) {
            for snap_entry in snap_entries.flatten() {
                let snap_path = snap_entry.path();
                if !snap_path.is_dir() {
                    continue;
                }

                let commit_hash = snap_entry.file_name().to_string_lossy().to_string();
                let files = scan_snapshot(&snap_path, repo_store, &mut physical_blobs, &mut warnings);

                let rev_size: u64 = files.iter().map(|f| f.size_on_disk).sum();
                let rev_last_modified = files
                    .iter()
                    .map(|f| f.blob_last_modified)
                    .max()
                    .unwrap_or(SystemTime::UNIX_EPOCH);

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
        repos_size_sum += repo_size;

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

    // Without a marked store this is the sum of per-repo sizes, as in Python.
    let total_size = match &store {
        Some(store) => physical_blobs.values().sum::<u64>() + shared_blobs::payload_total(store),
        None => repos_size_sum,
    };

    Ok(HFCacheInfo {
        cache_dir: cache_dir.to_path_buf(),
        repos,
        size_on_disk: total_size,
        incomplete_files,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        acquire_lock, blob_path, create_pointer_symlink, create_pointer_without_symlink, is_commit_hash, lock_path,
        no_exist_path, parse_repo_folder_name, read_commit_refs, read_ref, ref_path, repo_folder_name, scan_cache_dir,
        snapshot_path, write_ref,
    };
    use crate::cache::CacheScanWarning;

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
        let result = scan_cache_dir(&nonexistent).await.unwrap();
        assert_eq!(result.repos.len(), 0);
        assert_eq!(result.size_on_disk, 0);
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
        assert_eq!(result.incomplete_files.len(), 1);
        assert_eq!(result.incomplete_files[0].file_path, blobs.join("abc.incomplete"));
        assert_eq!(result.incomplete_size_on_disk(), 4);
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
        let snap = dir.path().join("models--org--repo/snapshots/abc123");
        std::fs::create_dir_all(&snap).unwrap();
        let pointer = snap.join("model.bin");
        std::os::unix::fs::symlink("../../blobs/missing", &pointer).unwrap();

        let result = scan_cache_dir(dir.path()).await.unwrap();

        assert!(result.repos[0].revisions[0].files.is_empty());
        assert!(matches!(
            result.warnings.as_slice(),
            [CacheScanWarning::UnresolvablePointer { path, .. }] if *path == pointer
        ));
    }
}
