//! Deletion of a single cached revision.
//!
//! Split into a planning pass that touches nothing and an apply pass that runs with every
//! doomed blob's lock held. The caller acquires those locks between the two.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::storage;
use crate::error::{HFError, HFResult};

/// Everything needed to delete one cached revision, computed by [`plan`] before any blob
/// lock is held and consumed by [`apply`] once they are.
#[derive(Debug)]
pub(crate) struct DeletePlan {
    pub(crate) cache_dir: PathBuf,
    pub(crate) repo_folder: String,
    pub(crate) repo: PathBuf,
    pub(crate) snapshots_dir: PathBuf,
    pub(crate) snap: PathBuf,
    pub(crate) commit: String,
    pub(crate) doomed: HashMap<PathBuf, u64>,
    pub(crate) snap_canon: Option<PathBuf>,
    pub(crate) blobs_dir_canon: Option<PathBuf>,
    /// Blob file names (etags) under `blobs/` referenced by the revision being deleted,
    /// whether or not another revision also references them at planning time. Locks must be
    /// acquired for every one of these, sorted, before [`apply`] runs: [`apply`] only ever
    /// removes blobs from this set, and decides which ones are unreferenced once the locks
    /// are held, since other revisions can be deleted or downloaded in the meantime.
    pub(crate) doomed_etags: Vec<String>,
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
/// lowercased, matching how snapshots and refs are written, so an uppercase hash can't match
/// the snapshot on a case-insensitive filesystem while missing its refs; otherwise `refs/<revision>` is consulted,
/// falling back to treating `revision` as a snapshot directory name when no such ref exists.
fn resolve_commit(cache_dir: &Path, repo_folder: &str, revision: &str) -> HFResult<String> {
    if storage::is_commit_hash(revision) {
        return Ok(revision.to_ascii_lowercase());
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

fn is_real_dir(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir())
}

/// Removes every ref file (recursively, since PR refs nest under `refs/pr/<n>`) whose
/// trimmed content names `commit`, then any directory under `refs_dir` left empty by that.
/// Recursion follows only real directories (including `refs_dir` itself), and only real
/// files (never symlinks) are read and removed, so a symlink planted in the repo can't be
/// used to read or delete something outside the cache.
fn remove_matching_refs(refs_dir: &Path, commit: &str) {
    if !is_real_dir(refs_dir) {
        return;
    }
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
            if std::fs::read_to_string(&path).is_ok_and(|c| c.trim() == commit) && try_delete(&path, "ref") {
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
}

/// Sum of file sizes under `dir`. Neither symlinks (including `dir` itself) nor unreadable
/// entries are followed.
fn dir_size(dir: &Path) -> u64 {
    if !is_real_dir(dir) {
        return 0;
    }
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

/// Removes a file, symlink, or directory tree, returning whether it was removed. Like
/// `huggingface_hub`'s `_try_delete_path`, failures are logged and skipped; unlike it, every
/// I/O error is, not just a missing path or a permission error, since by the time this runs
/// the snapshot is gone and aborting would strand whatever is left to delete.
fn try_delete(path: &Path, kind: &'static str) -> bool {
    let result = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    match result {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::warn!(kind, path = %path.display(), "couldn't delete: file not found");
            false
        },
        Err(e) => {
            tracing::warn!(kind, path = %path.display(), error = %e, "couldn't delete");
            false
        },
    }
}

/// Removes `dir` and returns the number of bytes it held, or `0` if it isn't a real
/// directory or couldn't be removed. A symlink in its place is removed without being followed.
fn remove_dir_and_size(dir: &Path, kind: &'static str) -> u64 {
    let size = dir_size(dir);
    if std::fs::symlink_metadata(dir).is_err() {
        return 0;
    }
    if try_delete(dir, kind) { size } else { 0 }
}

fn snapshots_empty(snapshots_dir: &Path) -> bool {
    match std::fs::read_dir(snapshots_dir) {
        Ok(mut entries) => entries.next().is_none(),
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Etags of everything under `blobs/`, with `.incomplete` stripped so an in-flight download
/// maps to the etag lock it holds. A missing `blobs/` yields an empty set.
fn blob_etags(blobs_dir: &Path) -> std::io::Result<HashSet<String>> {
    let entries = match std::fs::read_dir(blobs_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(e) => return Err(e),
    };
    let mut etags = HashSet::new();
    for entry in entries {
        let name = entry?.file_name().to_string_lossy().into_owned();
        let etag = match name.strip_suffix(".incomplete") {
            Some(stripped) => stripped.to_string(),
            None => name,
        };
        etags.insert(etag);
    }
    Ok(etags)
}

/// Once no snapshot is left, removes the whole repo folder, leftover refs, orphan blobs and
/// `.no_exist` included, as `huggingface_hub` does. Returns the bytes freed, or `None` if the
/// folder was kept.
///
/// A download holds its etag's lock from writing `blobs/<etag>.incomplete` until its snapshot
/// pointer exists, so every remaining blob's lock is taken first, without waiting: if any is
/// held, a download is in flight and the folder is kept. `held` are the etags whose locks the
/// caller already holds.
fn remove_repo_if_unused(
    cache_dir: &Path,
    repo_folder: &str,
    repo: &Path,
    snapshots_dir: &Path,
    held: &HashSet<String>,
) -> Option<u64> {
    if !snapshots_empty(snapshots_dir) {
        return None;
    }
    let blobs_dir = repo.join("blobs");
    let etags = blob_etags(&blobs_dir).ok()?;
    let mut guards = Vec::new();
    for etag in etags.difference(held) {
        match storage::try_acquire_lock(cache_dir, repo_folder, etag) {
            Ok(Some(guard)) => guards.push(guard),
            Ok(None) => {
                tracing::debug!(repo = %repo.display(), etag, "keeping repo folder: a download is in progress");
                return None;
            },
            Err(e) => {
                tracing::warn!(repo = %repo.display(), etag, error = %e, "keeping repo folder: couldn't lock blob");
                return None;
            },
        }
    }
    // A download may have started a new blob or linked a snapshot while the locks were taken.
    if !snapshots_empty(snapshots_dir) || !blob_etags(&blobs_dir).is_ok_and(|now| now.is_subset(&etags)) {
        return None;
    }
    let size = dir_size(repo);
    try_delete(repo, "repo").then_some(size)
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

    let doomed_etags = doomed
        .keys()
        .filter(|path| blobs_dir_canon.as_ref().is_some_and(|b| path.starts_with(b)))
        .filter_map(|path| path.file_name())
        .map(|etag| etag.to_string_lossy().into_owned())
        .collect();

    Ok(DeletePlan {
        cache_dir: cache_dir.to_path_buf(),
        repo_folder: repo_folder.to_string(),
        repo,
        snapshots_dir,
        snap,
        commit,
        doomed,
        snap_canon,
        blobs_dir_canon,
        doomed_etags,
    })
}

/// Execute a plan.
///
/// Every etag in [`DeletePlan::doomed_etags`] must be locked by the caller before this
/// runs, and those locks must stay held until it returns.
///
/// Returns [`HFError::LocalEntryNotFound`] if the snapshot is already gone (e.g. a concurrent
/// deletion of the same revision got there first). Fails without touching refs or blobs if
/// the snapshot directory can't be fully removed, so no surviving pointer is left dangling.
/// Past that point, failures to remove refs or blobs are logged and skipped.
pub(crate) fn apply(plan: DeletePlan) -> HFResult<ApplyOutcome> {
    let DeletePlan {
        cache_dir,
        repo_folder,
        repo,
        snapshots_dir,
        snap,
        commit,
        doomed,
        snap_canon,
        blobs_dir_canon,
        doomed_etags,
    } = plan;

    if std::fs::symlink_metadata(&snap).is_err() {
        return Err(HFError::LocalEntryNotFound {
            path: snap.display().to_string(),
        });
    }

    let removal = std::fs::remove_dir_all(&snap);
    if std::fs::symlink_metadata(&snap).is_ok() {
        let message = match removal {
            Err(e) => format!(
                "could not fully remove snapshot {}: {e}; some of its files may already be gone, but refs and \
                 blobs were left in place. Fix the directory's permissions and retry",
                snap.display()
            ),
            Ok(()) => format!(
                "snapshot {} was recreated by a concurrent download right after being removed; refs and blobs \
                 were left in place",
                snap.display()
            ),
        };
        return Err(HFError::Other(message));
    }
    remove_matching_refs(&repo.join("refs"), &commit);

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
        if blobs_dir_canon.as_ref().is_some_and(|b| path.starts_with(b)) {
            // Unix: pointer files are symlinks, so `path` is the real blob under `blobs/`,
            // one of `doomed_etags` whose lock the caller holds for the duration of this call.
            if try_delete(&path, "blob") {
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

    freed += remove_dir_and_size(&repo.join(".no_exist").join(&commit), "no_exist");

    let held: HashSet<String> = doomed_etags.into_iter().collect();
    let repo_freed = remove_repo_if_unused(&cache_dir, &repo_folder, &repo, &snapshots_dir, &held);
    if let Some(size) = repo_freed {
        freed += size;
    }

    Ok(ApplyOutcome {
        freed,
        repo_removed: repo_freed.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{apply, plan, storage, try_delete};
    use crate::error::HFError;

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
        assert!(!try_delete(&dir.path().join("missing"), "blob"));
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

        assert!(!result);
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
        // is a plain copy freed with the snapshot, and the blob it was copied from goes with
        // the repo folder.
        #[cfg(unix)]
        assert_eq!(outcome.freed, 7);
        #[cfg(not(unix))]
        assert_eq!(outcome.freed, 14);
        assert!(outcome.repo_removed);
        assert!(!repo.exists());
    }

    #[test]
    fn deleting_last_revision_removes_stale_refs_and_orphan_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs").join("orphan"), b"12345").unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "never_downloaded").unwrap();
        std::fs::create_dir_all(repo.join(".no_exist").join("other")).unwrap();
        std::fs::write(repo.join(".no_exist").join("other").join("missing.json"), b"").unwrap();

        let outcome = apply(plan(dir.path(), "models--o--n", "aaa").unwrap()).unwrap();

        assert!(outcome.repo_removed);
        assert!(!repo.exists());
        assert!(outcome.freed >= 5);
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
    fn symlinked_refs_and_no_exist_dirs_are_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();

        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("main"), "aaa").unwrap();
        std::os::unix::fs::symlink(outside.path(), repo.join("refs")).unwrap();
        std::fs::create_dir_all(repo.join(".no_exist")).unwrap();
        std::os::unix::fs::symlink(outside.path(), repo.join(".no_exist").join("aaa")).unwrap();

        let outcome = apply(plan(dir.path(), "models--o--n", "aaa").unwrap()).unwrap();

        assert_eq!(outcome.freed, 0);
        assert!(outside.path().join("main").exists());
        assert!(!repo.join(".no_exist").join("aaa").exists());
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
    fn deleting_last_revision_keeps_repo_with_in_flight_download() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let incomplete = blobs.join("inflight.incomplete");
        std::fs::write(&incomplete, b"partial").unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        let download_lock = storage::try_acquire_lock(dir.path(), "models--o--n", "inflight")
            .unwrap()
            .unwrap();

        let outcome = apply(plan(dir.path(), "models--o--n", "aaa").unwrap()).unwrap();
        drop(download_lock);

        assert!(!outcome.repo_removed);
        assert!(incomplete.exists());
        assert!(!repo.join("snapshots").join("aaa").exists());
    }

    #[test]
    fn deleting_last_revision_removes_stale_incomplete_blob() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs").join("crashed.incomplete"), b"partial").unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();

        let outcome = apply(plan(dir.path(), "models--o--n", "aaa").unwrap()).unwrap();

        assert!(outcome.repo_removed);
        assert!(!repo.exists());
    }

    #[test]
    fn apply_returns_not_found_when_snapshot_already_gone() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        std::fs::create_dir_all(repo.join("snapshots").join("aaa")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();

        let plan_result = plan(dir.path(), "models--o--n", "aaa").unwrap();
        std::fs::remove_dir(repo.join("snapshots").join("aaa")).unwrap();
        let err = apply(plan_result).unwrap_err();

        assert!(matches!(err, HFError::LocalEntryNotFound { .. }), "{err:?}");
    }

    #[test]
    fn uppercase_commit_hash_deletes_snapshot_and_its_refs() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let commit = "0123456789abcdef0123456789abcdef01234567";
        std::fs::create_dir_all(repo.join("snapshots").join(commit)).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("bbb")).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), commit).unwrap();

        let plan_result = plan(dir.path(), "models--o--n", &commit.to_ascii_uppercase()).unwrap();
        assert_eq!(plan_result.commit, commit);
        apply(plan_result).unwrap();

        assert!(!repo.join("snapshots").join(commit).exists());
        assert!(!repo.join("refs").join("main").exists());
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
