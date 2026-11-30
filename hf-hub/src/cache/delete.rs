//! Deletion of a single cached revision.
//!
//! Split into a planning pass that touches nothing and an apply pass that runs with every
//! doomed blob's lock held. The caller acquires those locks between the two.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::{shared_blobs, storage};
use crate::error::{HFError, HFResult};

/// Everything needed to delete one cached revision, computed by [`plan`] before any blob
/// lock is held and consumed by [`apply`] once they are.
#[derive(Debug)]
pub(crate) struct DeletePlan {
    pub(crate) repo: PathBuf,
    pub(crate) snapshots_dir: PathBuf,
    pub(crate) snap: PathBuf,
    pub(crate) commit: String,
    pub(crate) doomed: HashMap<PathBuf, u64>,
    pub(crate) snap_canon: Option<PathBuf>,
    pub(crate) blobs_dir_canon: Option<PathBuf>,
    /// Blob file names (etags) under `blobs/` referenced by the revision being deleted,
    /// whether or not another revision also references them at planning time, plus the
    /// etags of this repo's `blobs/<etag>` links into the shared-blob store that the
    /// revision reaches or, when it is the repo's only revision, that `blobs/` holds. Sorted
    /// and deduplicated. Locks must be acquired for every one of these, in order, before
    /// [`apply`] runs: [`apply`] only ever removes blobs and links from this set, and decides
    /// which ones are unreferenced once the locks are held, since other revisions can be
    /// deleted or downloaded in the meantime.
    pub(crate) doomed_etags: Vec<String>,
    pub(crate) cache_dir: PathBuf,
    /// Canonical shared-blob store directory, when the cache has one.
    pub(crate) store: Option<PathBuf>,
    /// Store entries the snapshot reaches, mapped to this repo's `blobs/<etag>` links to
    /// them. A pointer into the store canonicalizes to the store entry, outside `blobs/`.
    pub(crate) shared: HashMap<PathBuf, Vec<PathBuf>>,
}

/// Result of [`apply`]: bytes freed, and whether the repo folder was removed because no
/// revisions or other cached state were left.
#[derive(Debug)]
pub(crate) struct ApplyOutcome {
    pub(crate) freed: u64,
    pub(crate) repo_removed: bool,
}

/// Rejects an empty string, anything starting with `.`, and anything outside
/// `[A-Za-z0-9._-]`. A commit of `"."` would otherwise resolve back to the snapshots
/// directory itself and delete every revision in the repo; a leading `.` also rejects
/// `".."`, and the character allow-list rejects any path separator.
fn valid_commit(commit: &str) -> bool {
    !commit.is_empty()
        && !commit.starts_with('.')
        && commit
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Accepts ref names such as `main`, `v1.0` or `refs/pr/1`: `/`-separated components, none
/// of them empty, `.` or `..`, and no `\`, `:` or NUL anywhere, so the name can't escape
/// `refs/` as an absolute, drive-prefixed or parent-relative path on any platform.
fn valid_ref_name(name: &str) -> bool {
    !name.contains(['\\', ':', '\0'])
        && name
            .split('/')
            .all(|component| !component.is_empty() && component != "." && component != "..")
}

/// Resolves `revision` to the commit whose snapshot should be deleted. A full commit hash is
/// used as-is; otherwise `refs/<revision>` is consulted, falling back to treating
/// `revision` as a snapshot directory name when no such ref exists.
fn resolve_commit(cache_dir: &Path, repo_folder: &str, revision: &str) -> HFResult<String> {
    if storage::is_commit_hash(revision) {
        return Ok(revision.to_string());
    }
    if !valid_ref_name(revision) {
        return Err(HFError::InvalidParameter(format!("invalid revision: {revision:?}")));
    }
    let ref_file = storage::ref_path(cache_dir, repo_folder, revision);
    let is_ref_file = std::fs::symlink_metadata(&ref_file).is_ok_and(|meta| meta.is_file());
    if !is_ref_file {
        if valid_commit(revision) {
            return Ok(revision.to_string());
        }
        return Err(HFError::LocalEntryNotFound {
            path: ref_file.display().to_string(),
        });
    }
    let commit = std::fs::read_to_string(&ref_file)?.trim().to_string();
    if !valid_commit(&commit) {
        return Err(HFError::InvalidParameter(format!(
            "ref {revision:?} at {} points at an invalid commit: {commit:?}",
            ref_file.display()
        )));
    }
    Ok(commit)
}

fn is_dir_no_follow(entry: &std::fs::DirEntry) -> bool {
    entry.file_type().is_ok_and(|ft| ft.is_dir())
}

/// Recursively maps every file under `dir` to the canonicalized path it resolves to and
/// that path's size. On Unix, files under a `snapshots/<commit>` directory are symlinks
/// that resolve to `blobs/<etag>`; on Windows they are plain copies, so canonicalization
/// resolves to the file itself.
///
/// Recursion only follows real directories (`DirEntry::file_type`, which does not follow
/// symlinks) so a directory symlink planted under `dir` can't walk this function outside
/// the cache.
fn collect_targets(dir: &Path) -> HashMap<PathBuf, u64> {
    let mut out = HashMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            if is_dir_no_follow(&entry) {
                stack.push(entry.path());
                continue;
            }
            let path = entry.path();
            if let Ok(canonical) = std::fs::canonicalize(&path) {
                let size = std::fs::metadata(&canonical).map(|m| m.len()).unwrap_or(0);
                out.insert(canonical, size);
            }
        }
    }
    out
}

/// Removes every ref file (recursively, since PR refs nest under `refs/pr/<n>`) whose
/// trimmed content names `commit`, then any directory under `refs_dir` left empty by that.
/// Recursion follows only real directories, and only real files (never symlinks) are read
/// and removed, so a symlink planted under `refs_dir` can't be used to read or delete
/// something outside the cache.
fn remove_matching_refs(refs_dir: &Path, commit: &str) -> std::io::Result<()> {
    let mut stack = vec![refs_dir.to_path_buf()];
    let mut removed = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if is_dir_no_follow(&entry) {
                stack.push(entry.path());
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let path = entry.path();
            if std::fs::read_to_string(&path).is_ok_and(|c| c.trim() == commit) && try_delete(&path, "ref")? {
                removed.push(path);
            }
        }
    }
    for path in removed {
        let mut parent = path.parent();
        while let Some(dir) = parent
            && dir != refs_dir
            && std::fs::remove_dir(dir).is_ok()
        {
            parent = dir.parent();
        }
    }
    Ok(())
}

/// Sum of file sizes under `dir`. Neither symlinks nor unreadable entries are followed, so a
/// shared-store payload behind a symlink is never counted here; `shared_blobs::sweep`
/// reports it instead.
fn dir_size(dir: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            if is_dir_no_follow(&entry) {
                stack.push(entry.path());
                continue;
            }
            if let Ok(meta) = std::fs::symlink_metadata(entry.path()) {
                total += meta.len();
            }
        }
    }
    total
}

/// Removes a file, symlink, or directory tree, returning whether it was removed. Matching
/// `huggingface_hub`'s `_try_delete_path`, a missing path or a permission error is logged
/// and skipped; any other I/O error is returned.
pub(crate) fn try_delete(path: &Path, kind: &'static str) -> std::io::Result<bool> {
    let result = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    match result {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::warn!(kind, path = %path.display(), "couldn't delete: file not found");
            Ok(false)
        },
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            tracing::warn!(kind, path = %path.display(), error = %e, "couldn't delete: permission denied");
            Ok(false)
        },
        Err(e) => Err(e),
    }
}

/// Removes `dir` and returns the number of bytes it held, or `0` if it doesn't exist or
/// couldn't be removed.
fn remove_dir_and_size(dir: &Path, kind: &'static str) -> std::io::Result<u64> {
    if !dir.is_dir() {
        return Ok(0);
    }
    let size = dir_size(dir);
    Ok(if try_delete(dir, kind)? { size } else { 0 })
}

/// Removes `dir` if it is empty or missing. Returns `false` if it still exists.
fn remove_empty_dir(dir: &Path) -> bool {
    match std::fs::remove_dir(dir) {
        Ok(()) => true,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Removes `dir` and every directory nested in it, bottom-up, provided none of them holds
/// anything but other empty directories. Returns `false` if `dir` still exists.
fn remove_empty_tree(dir: &Path) -> bool {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if is_dir_no_follow(&entry) {
                remove_empty_tree(&entry.path());
            }
        }
    }
    remove_empty_dir(dir)
}

/// Removes the repo folder once no snapshot is left, but only if every subdirectory is
/// empty: a concurrent download may have created `blobs/<etag>.incomplete` or a fresh ref,
/// and those must survive. Only `remove_dir` is used, never a recursive removal.
fn remove_repo_if_empty(repo: &Path) -> bool {
    let snapshots_empty = std::fs::read_dir(repo.join("snapshots")).is_ok_and(|mut it| it.next().is_none());
    snapshots_empty
        && remove_empty_dir(&repo.join("blobs"))
        && remove_empty_tree(&repo.join(".no_exist"))
        && remove_empty_tree(&repo.join("refs"))
        && remove_empty_dir(&repo.join("snapshots"))
        && remove_empty_dir(repo)
}

/// Store entries reached from the pointers under `snap`, mapped to the repo-level
/// `blobs/<etag>` links the pointers go through.
fn collect_shared_links(store: &Path, blobs_dir: &Path, snap: &Path) -> HashMap<PathBuf, Vec<PathBuf>> {
    let mut out: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    let mut stack = vec![snap.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            if is_dir_no_follow(&entry) {
                stack.push(entry.path());
                continue;
            }
            if let Some((link, target)) = shared_blobs::repo_link_for_pointer(store, blobs_dir, &entry.path()) {
                let links = out.entry(target).or_default();
                if !links.contains(&link) {
                    links.push(link);
                }
            }
        }
    }
    out
}

fn etag_is_locked(doomed_etags: &[String], link: &Path) -> bool {
    link.file_name().is_some_and(|etag| {
        doomed_etags
            .binary_search_by(|e| e.as_str().cmp(&etag.to_string_lossy()))
            .is_ok()
    })
}

/// Whether `snap` is the only entry under `snapshots_dir`.
fn is_only_snapshot(snapshots_dir: &Path, snap: &Path) -> bool {
    std::fs::read_dir(snapshots_dir).is_ok_and(|entries| entries.flatten().all(|entry| entry.path() == snap))
}

/// Etags of the entries of a repo's `blobs/` directory that are symlinks into the store.
fn store_link_etags(store: &Path, blobs_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(blobs_dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| shared_blobs::store_target(store, &entry.path()).is_ok_and(|target| target.is_some()))
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

/// Once no snapshot is left, unlinks this repo's locked `blobs/<etag>` links into the
/// store and sweeps the payloads they pointed at, returning the bytes the sweeps freed. The
/// links hold no data of their own, so they would otherwise keep the repo folder from being
/// removed. Regular files under `blobs/` (blobs, `.incomplete` downloads) are never touched.
fn sweep_leftover_store_links(
    cache_dir: &Path,
    store: &Path,
    snapshots_dir: &Path,
    blobs_dir: &Path,
    doomed_etags: &[String],
) -> std::io::Result<u64> {
    let snapshots_empty = std::fs::read_dir(snapshots_dir).is_ok_and(|mut it| it.next().is_none());
    if !snapshots_empty {
        return Ok(0);
    }
    let Ok(entries) = std::fs::read_dir(blobs_dir) else {
        return Ok(0);
    };
    let mut freed = 0;
    for entry in entries.flatten() {
        let link = entry.path();
        if !etag_is_locked(doomed_etags, &link) {
            continue;
        }
        let Ok(Some(target)) = shared_blobs::store_target(store, &link) else {
            continue;
        };
        if try_delete(&link, "blob")? {
            freed += shared_blobs::sweep(cache_dir, store, &target);
        }
    }
    Ok(freed)
}

/// Paths under `snapshots_dir` (other than `snap` itself) that are still referenced,
/// mapped to their size. Used both by [`plan`] (to pick an initial set of candidate blobs
/// to lock) and, recomputed, by [`apply`] (to make the final call on what's actually still
/// referenced once the locks are held).
fn collect_keep(snapshots_dir: &Path, snap: &Path) -> HashMap<PathBuf, u64> {
    let mut keep = HashMap::new();
    if let Ok(entries) = std::fs::read_dir(snapshots_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path == snap || !is_dir_no_follow(&entry) {
                continue;
            }
            keep.extend(collect_targets(&path));
        }
    }
    keep
}

/// Plan the deletion of `revision` from the repo cached at `<cache_dir>/<repo_folder>`.
///
/// `revision` is a commit hash or a ref name (branch, tag, `refs/pr/<n>`) resolved through
/// the repo's `refs/` folder. Touches no state. Returns
/// [`crate::error::HFError::LocalEntryNotFound`] when the revision is not cached, and
/// [`crate::error::HFError::InvalidParameter`] when `revision` is malformed or the snapshot
/// is not a real directory under `snapshots/`.
pub(crate) fn plan(cache_dir: &Path, repo_folder: &str, revision: &str) -> HFResult<DeletePlan> {
    let commit = resolve_commit(cache_dir, repo_folder, revision)?;

    let repo = cache_dir.join(repo_folder);
    let snapshots_dir = repo.join("snapshots");
    let snap = snapshots_dir.join(&commit);

    if !snap.is_dir() {
        return Err(HFError::LocalEntryNotFound {
            path: snap.display().to_string(),
        });
    }
    // A symlinked "snapshot" could point anywhere, and `apply` would then remove the wrong
    // directory tree.
    if !std::fs::symlink_metadata(&snap)?.file_type().is_dir() {
        return Err(HFError::InvalidParameter(format!("invalid commit: {commit:?}")));
    }

    let doomed = collect_targets(&snap);
    // Captured now, before `apply` deletes `snap`, so it stays resolvable for the
    // Windows-copy case handled there.
    let snap_canon = std::fs::canonicalize(&snap).ok();
    let blobs_dir_canon = std::fs::canonicalize(repo.join("blobs")).ok();
    let store = shared_blobs::store_dir(cache_dir);
    let shared = match (&store, &blobs_dir_canon) {
        (Some(store), Some(blobs_dir)) => collect_shared_links(store, blobs_dir, &snap),
        _ => HashMap::new(),
    };

    let mut doomed_etags: Vec<String> = doomed
        .keys()
        .filter(|path| blobs_dir_canon.as_ref().is_some_and(|b| path.starts_with(b)))
        .filter_map(|path| path.file_name())
        .chain(shared.values().flatten().filter_map(|link| link.file_name()))
        .map(|etag| etag.to_string_lossy().into_owned())
        .collect();
    if let (Some(store), Some(blobs_dir)) = (&store, &blobs_dir_canon)
        && is_only_snapshot(&snapshots_dir, &snap)
    {
        doomed_etags.extend(store_link_etags(store, blobs_dir));
    }
    doomed_etags.sort();
    doomed_etags.dedup();

    Ok(DeletePlan {
        repo,
        snapshots_dir,
        snap,
        commit,
        doomed,
        snap_canon,
        blobs_dir_canon,
        doomed_etags,
        cache_dir: cache_dir.to_path_buf(),
        store,
        shared,
    })
}

/// Execute a plan.
///
/// Every etag in [`DeletePlan::doomed_etags`] must be locked by the caller before this
/// runs, and those locks must stay held until it returns.
///
/// Fails without touching refs or blobs if the snapshot directory can't be fully removed,
/// so no surviving pointer is left dangling.
pub(crate) fn apply(plan: DeletePlan) -> HFResult<ApplyOutcome> {
    let DeletePlan {
        repo,
        snapshots_dir,
        snap,
        commit,
        doomed,
        snap_canon,
        blobs_dir_canon,
        doomed_etags,
        cache_dir,
        store,
        shared,
    } = plan;

    let removal = std::fs::remove_dir_all(&snap);
    if std::fs::symlink_metadata(&snap).is_ok() {
        let reason = match removal {
            Err(e) => e.to_string(),
            Ok(()) => "it reappeared after removal".to_string(),
        };
        return Err(HFError::Other(format!(
            "could not remove snapshot {}: {reason}; its refs and blobs were left untouched, fix the \
             directory's permissions and retry",
            snap.display()
        )));
    }
    remove_matching_refs(&repo.join("refs"), &commit)?;

    // Recompute `keep` now, with every doomed blob's lock held, instead of trusting a set
    // computed before locking. A download that held one of these locks before this deletion
    // acquired it may have linked a new snapshot pointer onto the blob in the meantime, and a
    // concurrent deletion of another revision may have dropped a reference to it.
    let keep = collect_keep(&snapshots_dir, &snap);

    let mut freed: u64 = 0;
    for (path, size) in doomed {
        if keep.contains_key(&path) {
            continue;
        }
        if let (Some(store), Some(links)) = (&store, shared.get(&path)) {
            // Shared-blob store: unlink this repo's `blobs/<etag>` links, then delete the
            // payload only if no other repo still references it.
            for link in links.iter().filter(|link| etag_is_locked(&doomed_etags, link)) {
                try_delete(link, "blob")?;
            }
            freed += shared_blobs::sweep(&cache_dir, store, &path);
            continue;
        }
        if blobs_dir_canon.as_ref().is_some_and(|b| path.starts_with(b)) {
            // Unix: pointer files are symlinks, so `path` is the real blob under `blobs/`,
            // one of `doomed_etags` whose lock the caller holds for the duration of this call.
            if try_delete(&path, "blob")? {
                freed += size;
            }
        } else if snap_canon.as_ref().is_some_and(|s| path.starts_with(s)) {
            // Windows: pointer files are plain copies, not symlinks, so canonicalizing a
            // snapshot file returns the snapshot file itself. It was already removed with the
            // snapshot above, and — matching the Python reference implementation — the blob
            // under `blobs/` is left alone, since a plain copy carries no on-disk link back
            // to it.
            freed += size;
        }
        // Anything else canonicalized somewhere outside both `blobs/` and this snapshot
        // (e.g. a symlink escaping the cache) is left untouched and not counted as freed.
    }

    freed += remove_dir_and_size(&repo.join(".no_exist").join(&commit), "no_exist")?;

    if let (Some(store), Some(blobs_dir)) = (&store, &blobs_dir_canon) {
        freed += sweep_leftover_store_links(&cache_dir, store, &snapshots_dir, blobs_dir, &doomed_etags)?;
    }

    let repo_removed = remove_repo_if_empty(&repo);

    Ok(ApplyOutcome { freed, repo_removed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_symlinked_repo(cache_dir: &Path) -> PathBuf {
        let repo = cache_dir.join("models--o--n");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("shared"), b"12345").unwrap();
        std::fs::write(blobs.join("only_a"), b"1234567").unwrap();

        let snap_a = repo.join("snapshots").join("aaa");
        std::fs::create_dir_all(&snap_a).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("../../blobs/shared", snap_a.join("s.txt")).unwrap();
            std::os::unix::fs::symlink("../../blobs/only_a", snap_a.join("a.txt")).unwrap();
        }

        let snap_b = repo.join("snapshots").join("bbb");
        std::fs::create_dir_all(&snap_b).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("../../blobs/shared", snap_b.join("s.txt")).unwrap();
        }

        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "aaa").unwrap();

        repo
    }

    #[test]
    fn try_delete_skips_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!try_delete(&dir.path().join("missing"), "blob").unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn try_delete_skips_permission_denied() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let locked = dir.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        let file = locked.join("blob");
        std::fs::write(&file, b"x").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();

        let result = try_delete(&file, "blob");
        let still_there = file.exists();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(!result.unwrap());
        assert!(still_there);
    }

    #[test]
    fn plan_rejects_empty_commit() {
        let dir = tempfile::tempdir().unwrap();
        let err = plan(dir.path(), "models--o--n", "").unwrap_err();
        assert!(matches!(err, HFError::InvalidParameter(_)));
    }

    #[test]
    fn plan_rejects_dot_commit() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();

        let err = plan(dir.path(), "models--o--n", ".").unwrap_err();

        assert!(matches!(err, HFError::InvalidParameter(_)));
        assert!(repo.join("snapshots").join("aaa").is_dir());
    }

    #[test]
    fn plan_rejects_dotdot_commit() {
        let dir = tempfile::tempdir().unwrap();
        let err = plan(dir.path(), "models--o--n", "..").unwrap_err();
        assert!(matches!(err, HFError::InvalidParameter(_)));
    }

    #[test]
    fn plan_rejects_path_separator_commit() {
        let dir = tempfile::tempdir().unwrap();
        let err = plan(dir.path(), "models--o--n", "../x").unwrap_err();
        assert!(matches!(err, HFError::InvalidParameter(_)));
    }

    #[test]
    fn plan_returns_local_entry_not_found_for_missing_revision() {
        let dir = tempfile::tempdir().unwrap();
        let err = plan(dir.path(), "models--o--n", "nope").unwrap_err();
        assert!(matches!(err, HFError::LocalEntryNotFound { .. }));
    }

    #[cfg(not(windows))]
    #[test]
    fn plan_rejects_symlinked_snapshot_directory() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let snapshots = repo.join("snapshots");
        std::fs::create_dir_all(&snapshots).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), snapshots.join("aaa")).unwrap();

        let err = plan(dir.path(), "models--o--n", "aaa").unwrap_err();

        assert!(matches!(err, HFError::InvalidParameter(_)));
    }

    #[cfg(not(windows))]
    #[test]
    fn delete_frees_unreferenced_blob_but_keeps_shared_blob() {
        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());

        let mut plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        plan_result.doomed_etags.sort();
        assert_eq!(plan_result.doomed_etags, vec!["only_a".to_string(), "shared".to_string()]);
        let outcome = apply(plan_result).unwrap();

        assert_eq!(outcome.freed, 7);
        assert!(!outcome.repo_removed);
        assert!(!repo.join("snapshots").join("aaa").exists());
        assert!(repo.join("snapshots").join("bbb").is_dir());
        assert!(repo.join("blobs").join("shared").exists(), "blob referenced by bbb must survive");
        assert!(!repo.join("blobs").join("only_a").exists(), "unreferenced blob must be freed");
    }

    #[test]
    fn delete_removes_matching_refs_including_nested_pr_refs() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();
        std::fs::create_dir_all(repo.join("refs").join("pr")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "bbb").unwrap();
        std::fs::write(repo.join("refs").join("pr").join("3"), "aaa").unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        apply(plan_result).unwrap();

        assert!(!repo.join("refs").join("pr").exists(), "emptied ref directories are removed");
        assert!(repo.join("refs").join("main").exists());
        assert!(repo.join("snapshots").join("bbb").is_dir());
    }

    #[test]
    fn delete_removes_no_exist_dir_without_removing_repo() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();
        let no_exist_dir = repo.join(".no_exist").join("aaa");
        std::fs::create_dir_all(&no_exist_dir).unwrap();
        std::fs::write(no_exist_dir.join("missing.json"), b"").unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        let outcome = apply(plan_result).unwrap();

        assert!(!no_exist_dir.exists());
        assert!(!outcome.repo_removed);
        assert!(repo.join("snapshots").join("bbb").is_dir());
    }

    #[test]
    fn deleting_last_revision_removes_repo_folder_and_reports_repo_removed() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("only"), b"1234567").unwrap();
        let snap = repo.join("snapshots").join("aaa");
        std::fs::create_dir_all(&snap).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("../../blobs/only", snap.join("a.txt")).unwrap();
        #[cfg(not(unix))]
        std::fs::write(snap.join("a.txt"), b"1234567").unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        let outcome = apply(plan_result).unwrap();

        // On Unix the pointer is a symlink resolving to the blob, which is freed. On Windows it
        // is a plain copy: its bytes are freed with the snapshot, but the blob it was copied
        // from is not linked to it and stays, so the repo folder isn't empty and survives.
        assert_eq!(outcome.freed, 7);
        #[cfg(unix)]
        {
            assert!(outcome.repo_removed);
            assert!(!repo.exists());
        }
        #[cfg(not(unix))]
        {
            assert!(!outcome.repo_removed);
            assert!(blobs.join("only").exists());
        }
    }

    #[test]
    fn windows_shaped_copies_free_snapshot_bytes_and_spare_shared_blob() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("etag1"), b"123456789").unwrap();

        let snap_a = repo.join("snapshots").join("aaa");
        std::fs::create_dir_all(&snap_a).unwrap();
        std::fs::write(snap_a.join("cfg.txt"), b"123456789").unwrap();

        let snap_b = repo.join("snapshots").join("bbb");
        std::fs::create_dir_all(&snap_b).unwrap();
        std::fs::write(snap_b.join("cfg.txt"), b"123456789").unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        let outcome = apply(plan_result).unwrap();

        assert_eq!(outcome.freed, 9);
        assert!(!repo.join("snapshots").join("aaa").exists());
        assert!(repo.join("snapshots").join("bbb").is_dir());
        assert!(
            blobs.join("etag1").exists(),
            "blob should survive until the last revision referencing it is removed"
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn apply_rechecks_keep_set_and_spares_blob_that_gained_a_new_reference() {
        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();

        // Simulate a concurrent download that held this blob's lock before the deletion
        // acquired it and linked a brand new snapshot pointer onto it between planning and
        // locking.
        let snap_c = repo.join("snapshots").join("ccc");
        std::fs::create_dir_all(&snap_c).unwrap();
        std::os::unix::fs::symlink("../../blobs/only_a", snap_c.join("c.txt")).unwrap();

        let outcome = apply(plan_result).unwrap();

        assert_eq!(outcome.freed, 0);
        assert!(!outcome.repo_removed);
        assert!(
            repo.join("blobs").join("only_a").exists(),
            "blob gained a new reference after planning and must survive"
        );
        assert!(!repo.join("snapshots").join("aaa").exists());
        assert!(repo.join("snapshots").join("bbb").is_dir());
        assert!(repo.join("snapshots").join("ccc").is_dir());
    }

    #[cfg(not(windows))]
    #[test]
    fn refs_directory_symlink_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());

        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), b"do not touch").unwrap();
        std::os::unix::fs::symlink(outside.path(), repo.join("refs").join("evil")).unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        apply(plan_result).unwrap();

        assert!(outside.path().join("secret.txt").exists());
    }

    #[cfg(not(windows))]
    #[test]
    fn escaping_symlink_target_survives_and_is_not_counted() {
        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());

        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("escaped.bin");
        std::fs::write(&outside_file, b"0123456789").unwrap();
        std::os::unix::fs::symlink(&outside_file, repo.join("snapshots").join("aaa").join("e.bin")).unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        let outcome = apply(plan_result).unwrap();

        assert_eq!(outcome.freed, 7);
        assert!(outside_file.exists());
    }

    #[test]
    fn deleting_last_revision_keeps_repo_with_incomplete_blob() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let incomplete = blobs.join("inflight.incomplete");
        std::fs::write(&incomplete, b"partial").unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();

        let outcome = apply(plan(dir.path(), "models--o--n", "aaa").unwrap()).unwrap();

        assert!(!outcome.repo_removed);
        assert!(incomplete.exists());
        assert!(!repo.join("snapshots").join("aaa").exists());
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_that_cannot_be_removed_errors_and_leaves_blobs_and_refs() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());
        let locked = repo.join("snapshots").join("aaa").join("sub");
        std::fs::create_dir(&locked).unwrap();
        std::os::unix::fs::symlink("../../../blobs/only_a", locked.join("b.txt")).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::write(locked.join("probe"), b"").is_ok() {
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
            eprintln!("skipping: running with privileges that bypass directory permissions");
            return;
        }

        let result = apply(plan(dir.path(), "models--o--n", "aaa").unwrap());
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(result.is_err());
        assert!(repo.join("blobs").join("only_a").exists());
        assert!(repo.join("blobs").join("shared").exists());
        assert!(repo.join("refs").join("main").exists());
    }

    #[cfg(not(windows))]
    #[test]
    fn branch_name_deletes_its_snapshot_and_ref() {
        let dir = tempfile::tempdir().unwrap();
        let repo = write_symlinked_repo(dir.path());

        let outcome = apply(plan(dir.path(), "models--o--n", "main").unwrap()).unwrap();

        assert_eq!(outcome.freed, 7);
        assert!(!repo.join("snapshots").join("aaa").exists());
        assert!(repo.join("snapshots").join("bbb").is_dir());
        assert!(!repo.join("refs").join("main").exists());
        assert!(!repo.join("blobs").join("only_a").exists());
    }

    #[test]
    fn nested_ref_name_resolves_to_its_commit() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();
        std::fs::create_dir_all(repo.join("refs").join("refs").join("pr")).unwrap();
        std::fs::write(repo.join("refs").join("refs").join("pr").join("1"), "bbb\n").unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "refs/pr/1").unwrap();
        assert_eq!(plan_result.commit, "bbb");
        apply(plan_result).unwrap();

        assert!(repo.join("snapshots").join("aaa").is_dir());
        assert!(!repo.join("snapshots").join("bbb").exists());
        assert!(!repo.join("refs").join("refs").exists());
    }

    #[test]
    fn path_traversal_ref_names_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();

        for revision in [
            "../../x",
            "refs/../../x",
            "/etc/passwd",
            "refs//pr",
            "a\\..\\b",
            "C:x",
            "refs/./main",
        ] {
            let err = plan(dir.path(), "models--o--n", revision).unwrap_err();
            assert!(matches!(err, HFError::InvalidParameter(_)), "{revision:?}: {err:?}");
        }
        assert!(repo.join("snapshots").join("aaa").is_dir());
    }

    #[test]
    fn ref_pointing_at_invalid_commit_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots")).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "..").unwrap();

        let err = plan(dir.path(), "models--o--n", "main").unwrap_err();

        assert!(matches!(err, HFError::InvalidParameter(_)));
        assert!(repo.join("snapshots").is_dir());
    }
}
