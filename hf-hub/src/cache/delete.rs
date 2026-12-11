//! Delete cached revisions or files, mirroring `huggingface_hub`'s
//! `HFCacheInfo.delete_revisions` / `delete_files` and `DeleteCacheStrategy.execute`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use super::{CachedFileInfo, CachedRepoInfo, CachedRevisionInfo, HFCacheInfo, shared_blobs};
use crate::error::{HFError, HFResult};

/// Plan for deleting cached revisions or files, returned by
/// [`HFCacheInfo::delete_revisions`] and [`HFCacheInfo::delete_files`].
///
/// Nothing is deleted until [`execute`](Self::execute) is called, so the plan doubles as a dry
/// run: inspect [`expected_freed_size`](Self::expected_freed_size) or the paths first.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DeleteCacheStrategy {
    /// Bytes expected to be freed once the strategy is executed.
    pub expected_freed_size: u64,
    /// Blob files to delete.
    pub blobs: BTreeSet<PathBuf>,
    /// Ref files to delete.
    pub refs: BTreeSet<PathBuf>,
    /// Entire repo folders to delete.
    pub repos: BTreeSet<PathBuf>,
    /// Snapshot directories to delete.
    pub snapshots: BTreeSet<PathBuf>,
    /// Individual snapshot entries to delete. Their blobs are deleted only if listed in
    /// [`blobs`](Self::blobs).
    pub files: BTreeSet<PathBuf>,
    /// Cache directory the strategy was computed from, used to collect shared-blob store
    /// payloads that the deletion leaves unreferenced.
    pub cache_dir: PathBuf,
}

impl HFCacheInfo {
    /// Prepare the deletion of one or more cached revisions, identified by commit hash.
    ///
    /// Revisions may belong to different cached repos. Hashes not found in the cache are logged
    /// as a warning and skipped. When every cached revision of a repo is selected, the whole repo
    /// folder is deleted; otherwise the selected snapshots and the refs pointing at them are
    /// deleted, along with the blobs no remaining revision references.
    ///
    /// Returns a [`DeleteCacheStrategy`] that must be [executed](DeleteCacheStrategy::execute).
    ///
    /// ```no_run
    /// # fn run(client: &hf_hub::HFClientSync) -> hf_hub::HFResult<()> {
    /// let cache = client.scan_cache().send()?;
    /// let strategy = cache.delete_revisions(["81fd1d6e7847c99f5862c9fb81387956d99ec7aa"]);
    /// println!("Will free {} bytes", strategy.expected_freed_size);
    /// strategy.execute()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn delete_revisions<I, S>(&self, revisions: I) -> DeleteCacheStrategy
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let requested: HashSet<String> = revisions.into_iter().map(|r| r.as_ref().to_string()).collect();

        let mut found: HashSet<&str> = HashSet::new();
        let mut repos_with_revisions: Vec<(&CachedRepoInfo, Vec<&CachedRevisionInfo>)> = Vec::new();
        for repo in &self.repos {
            let selected: Vec<&CachedRevisionInfo> = repo
                .revisions
                .iter()
                .filter(|revision| requested.contains(&revision.commit_hash))
                .collect();
            if !selected.is_empty() {
                found.extend(selected.iter().map(|revision| revision.commit_hash.as_str()));
                repos_with_revisions.push((repo, selected));
            }
        }

        let mut missing: Vec<&str> = requested
            .iter()
            .map(String::as_str)
            .filter(|hash| !found.contains(hash))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            tracing::warn!(revisions = %missing.join(", "), "Revision(s) not found - cannot delete them");
        }

        let mut blobs = BTreeSet::new();
        let mut refs = BTreeSet::new();
        let mut repos = BTreeSet::new();
        let mut snapshots = BTreeSet::new();
        let mut blobs_to_unlink: HashMap<PathBuf, u64> = HashMap::new();

        for (repo, revisions_to_delete) in repos_with_revisions {
            let is_deleted = |revision: &CachedRevisionInfo| {
                revisions_to_delete
                    .iter()
                    .any(|deleted| deleted.commit_hash == revision.commit_hash)
            };
            let other_revisions: Vec<&CachedRevisionInfo> = repo.revisions.iter().filter(|r| !is_deleted(r)).collect();

            if other_revisions.is_empty() {
                repos.insert(repo.repo_path.clone());
                for file in repo.revisions.iter().flat_map(|revision| &revision.files) {
                    blobs_to_unlink.insert(file.blob_path.clone(), file.size_on_disk);
                }
                continue;
            }

            let other_blob_paths: HashSet<&Path> = other_revisions
                .iter()
                .flat_map(|revision| &revision.files)
                .map(|file| file.blob_path.as_path())
                .collect();
            for revision in revisions_to_delete {
                snapshots.insert(revision.snapshot_path.clone());
                for ref_name in &revision.refs {
                    refs.insert(repo.repo_path.join("refs").join(ref_name));
                }
                for file in &revision.files {
                    // Files stored directly in the snapshot (copies where symlinks are not
                    // supported, or files a user created there) go away with the snapshot.
                    if file.blob_path.starts_with(&revision.snapshot_path) {
                        blobs_to_unlink.insert(file.blob_path.clone(), file.size_on_disk);
                        continue;
                    }
                    if !other_blob_paths.contains(file.blob_path.as_path()) {
                        blobs.insert(file.blob_path.clone());
                        blobs_to_unlink.insert(file.blob_path.clone(), file.size_on_disk);
                    }
                }
            }
        }

        DeleteCacheStrategy {
            expected_freed_size: expected_freed_size(&blobs_to_unlink, &self.cache_dir),
            blobs,
            refs,
            repos,
            snapshots,
            files: BTreeSet::new(),
            cache_dir: self.cache_dir.clone(),
        }
    }

    /// Prepare the deletion of individual cached files.
    ///
    /// Only the snapshot entries are removed. A blob is deleted only if no other cached file
    /// references it, so blobs shared with other revisions are kept. Refs and snapshot
    /// directories are kept as well, even if a snapshot ends up empty. To delete whole revisions
    /// or repos, use [`delete_revisions`](Self::delete_revisions).
    ///
    /// Returns a [`DeleteCacheStrategy`] that must be [executed](DeleteCacheStrategy::execute).
    pub fn delete_files<'a, I>(&self, files: I) -> DeleteCacheStrategy
    where
        I: IntoIterator<Item = &'a CachedFileInfo>,
    {
        let selected: Vec<&CachedFileInfo> = files.into_iter().collect();
        let file_paths: BTreeSet<PathBuf> = selected.iter().map(|file| file.file_path.clone()).collect();
        let retained_blobs: HashSet<&Path> = self
            .repos
            .iter()
            .flat_map(|repo| &repo.revisions)
            .flat_map(|revision| &revision.files)
            .filter(|file| !file_paths.contains(&file.file_path))
            .map(|file| file.blob_path.as_path())
            .collect();
        let blobs_to_unlink: HashMap<PathBuf, u64> = selected
            .iter()
            .filter(|file| !retained_blobs.contains(file.blob_path.as_path()))
            .map(|file| (file.blob_path.clone(), file.size_on_disk))
            .collect();
        let blobs = blobs_to_unlink
            .keys()
            .filter(|blob_path| !file_paths.contains(*blob_path))
            .cloned()
            .collect();

        DeleteCacheStrategy {
            expected_freed_size: expected_freed_size(&blobs_to_unlink, &self.cache_dir),
            blobs,
            refs: BTreeSet::new(),
            repos: BTreeSet::new(),
            snapshots: BTreeSet::new(),
            files: file_paths,
            cache_dir: self.cache_dir.clone(),
        }
    }
}

impl DeleteCacheStrategy {
    /// Execute the strategy.
    ///
    /// Deletion order keeps the cache consistent: snapshot entries, repos, snapshots and refs
    /// go before blobs, so a ref or snapshot pointer never refers to a deleted blob. Paths that
    /// are already gone or can't be removed for lack of permission are logged and skipped; any
    /// other I/O error stops execution and is returned. Interrupting execution may leave the
    /// cache partially deleted. Payloads in the shared-blob store are deleted only once no
    /// repo links to them anymore.
    ///
    /// This is blocking filesystem work; from async code, run it with
    /// `tokio::task::spawn_blocking`.
    pub fn execute(&self) -> HFResult<()> {
        // Record shared targets before their repo links are deleted; only those are swept.
        let mut shared_store_paths: HashSet<PathBuf> = HashSet::new();
        if shared_blobs::is_marked(&self.cache_dir) {
            let mut blob_paths: Vec<PathBuf> = self.blobs.iter().cloned().collect();
            for repo_path in &self.repos {
                if let Ok(entries) = std::fs::read_dir(repo_path.join("blobs")) {
                    blob_paths.extend(entries.flatten().map(|entry| entry.path()));
                }
            }
            for blob_path in blob_paths {
                if let Some(store_path) = shared_blobs::target(&blob_path, &self.cache_dir) {
                    shared_store_paths.insert(store_path);
                }
            }
        }

        // Unlink snapshot entries first: if it fails, their blobs must not be deleted.
        for path in &self.files {
            match std::fs::remove_file(path) {
                Err(e) if e.kind() != ErrorKind::NotFound => {
                    return Err(HFError::LocalIo {
                        path: path.clone(),
                        source: e,
                    });
                },
                _ => {},
            }
        }
        for path in &self.repos {
            try_delete_path(path, "repo")?;
        }
        for path in &self.snapshots {
            try_delete_path(path, "snapshot")?;
        }
        for path in &self.refs {
            try_delete_path(path, "ref")?;
        }
        for path in &self.blobs {
            try_delete_path(path, "blob")?;
        }

        for store_path in &shared_store_paths {
            shared_blobs::sweep(store_path, &self.cache_dir);
        }

        tracing::debug!(expected_freed_size = self.expected_freed_size, "cache deletion done");
        Ok(())
    }
}

/// Bytes freed by unlinking `blobs_to_unlink`. Regular blobs count their scanned size. A link
/// into the shared-blob store counts its payload once, and only when every valid reference to
/// the payload is part of the deletion.
fn expected_freed_size(blobs_to_unlink: &HashMap<PathBuf, u64>, cache_dir: &Path) -> u64 {
    if !shared_blobs::is_marked(cache_dir) {
        return blobs_to_unlink.values().sum();
    }
    let mut freed = 0;
    let mut shared_store_paths = HashSet::new();
    for (blob_path, size) in blobs_to_unlink {
        match shared_blobs::target(blob_path, cache_dir) {
            Some(store_path) => {
                shared_store_paths.insert(store_path);
            },
            None => freed += size,
        }
    }
    let blob_paths_to_delete: HashSet<PathBuf> = blobs_to_unlink.keys().cloned().collect();
    for store_path in shared_store_paths {
        freed += shared_blobs::expected_freed_size(&store_path, &blob_paths_to_delete, cache_dir);
    }
    freed
}

/// Delete a file, symlink or directory tree. A missing path or a permission error is logged
/// and skipped; other I/O errors are returned.
fn try_delete_path(path: &Path, path_type: &'static str) -> HFResult<()> {
    tracing::debug!(path_type, path = %path.display(), "delete");
    let result = std::fs::symlink_metadata(path).and_then(|meta| {
        if meta.is_dir() {
            std::fs::remove_dir_all(path)
        } else {
            std::fs::remove_file(path)
        }
    });
    match result {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            tracing::warn!(path_type, path = %path.display(), "couldn't delete: file not found");
            Ok(())
        },
        Err(e) if e.kind() == ErrorKind::PermissionDenied => {
            tracing::warn!(path_type, path = %path.display(), error = %e, "couldn't delete: permission denied");
            Ok(())
        },
        Err(e) => Err(HFError::LocalIo {
            path: path.to_path_buf(),
            source: e,
        }),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};

    use super::super::storage::scan_cache_dir;
    use super::super::{CachedFileInfo, HFCacheInfo};

    const REPO: &str = "models--org--repo";
    const COMMIT_1: &str = "1111111111111111111111111111111111111111";
    const COMMIT_2: &str = "2222222222222222222222222222222222222222";

    fn write_blob(cache: &Path, repo: &str, etag: &str, content: &[u8]) {
        let blobs = cache.join(repo).join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join(etag), content).unwrap();
    }

    fn link_snapshot_file(cache: &Path, repo: &str, commit: &str, file: &str, etag: &str) {
        let snap = cache.join(repo).join("snapshots").join(commit);
        std::fs::create_dir_all(&snap).unwrap();
        symlink(format!("../../blobs/{etag}"), snap.join(file)).unwrap();
    }

    fn write_ref(cache: &Path, repo: &str, name: &str, commit: &str) {
        let path = cache.join(repo).join("refs").join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, commit).unwrap();
    }

    /// `COMMIT_1` has `a.bin` (shared) and `b.bin`; `COMMIT_2` (`main`) has `a.bin` (shared)
    /// and `c.bin`.
    fn write_two_revisions(cache: &Path) {
        write_blob(cache, REPO, "shared", b"0123456789");
        write_blob(cache, REPO, "only1", b"abc");
        write_blob(cache, REPO, "only2", b"defgh");
        link_snapshot_file(cache, REPO, COMMIT_1, "a.bin", "shared");
        link_snapshot_file(cache, REPO, COMMIT_1, "b.bin", "only1");
        link_snapshot_file(cache, REPO, COMMIT_2, "a.bin", "shared");
        link_snapshot_file(cache, REPO, COMMIT_2, "c.bin", "only2");
        write_ref(cache, REPO, "main", COMMIT_2);
        write_ref(cache, REPO, "refs/pr/1", COMMIT_1);
    }

    async fn scan(cache: &Path) -> (HFCacheInfo, PathBuf) {
        let info = scan_cache_dir(cache).await.unwrap();
        let resolved = info.cache_dir.clone();
        (info, resolved)
    }

    fn file<'a>(info: &'a HFCacheInfo, commit: &str, name: &str) -> &'a CachedFileInfo {
        info.repos
            .iter()
            .flat_map(|r| &r.revisions)
            .filter(|rev| rev.commit_hash == commit)
            .flat_map(|rev| &rev.files)
            .find(|f| f.file_name == name)
            .unwrap()
    }

    #[tokio::test]
    async fn delete_revision_keeps_blobs_used_by_other_revisions() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let (info, cache) = scan(dir.path()).await;
        let repo = cache.join(REPO);

        let strategy = info.delete_revisions([COMMIT_1]);

        assert_eq!(strategy.expected_freed_size, 3);
        assert_eq!(strategy.blobs.iter().collect::<Vec<_>>(), [&repo.join("blobs/only1")]);
        assert_eq!(strategy.refs.iter().collect::<Vec<_>>(), [&repo.join("refs/refs/pr/1")]);
        assert_eq!(strategy.snapshots.iter().collect::<Vec<_>>(), [&repo.join("snapshots").join(COMMIT_1)]);
        assert!(strategy.repos.is_empty());

        strategy.execute().unwrap();

        assert!(!repo.join("blobs/only1").exists());
        assert!(!repo.join("snapshots").join(COMMIT_1).exists());
        assert!(!repo.join("refs/refs/pr/1").exists());
        assert!(repo.join("blobs/shared").exists());
        assert!(repo.join("refs/main").exists());
        let (rescan, _) = scan(dir.path()).await;
        assert_eq!(rescan.repos[0].revisions.len(), 1);
        assert_eq!(rescan.size_on_disk, 15);
    }

    #[tokio::test]
    async fn delete_all_revisions_removes_repo() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let (info, cache) = scan(dir.path()).await;

        let strategy = info.delete_revisions([COMMIT_1, COMMIT_2]);

        assert_eq!(strategy.expected_freed_size, 18);
        assert_eq!(strategy.repos.iter().collect::<Vec<_>>(), [&cache.join(REPO)]);
        assert!(strategy.blobs.is_empty() && strategy.refs.is_empty() && strategy.snapshots.is_empty());

        strategy.execute().unwrap();
        assert!(!cache.join(REPO).exists());
    }

    #[tokio::test]
    async fn delete_unknown_revision_is_a_no_op() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let (info, _) = scan(dir.path()).await;

        let strategy = info.delete_revisions(["ffffffffffffffffffffffffffffffffffffffff"]);

        assert_eq!(strategy.expected_freed_size, 0);
        assert!(strategy.blobs.is_empty() && strategy.repos.is_empty() && strategy.snapshots.is_empty());
        strategy.execute().unwrap();
    }

    #[tokio::test]
    async fn delete_revision_counts_copied_files_without_deleting_them_twice() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let snap = dir.path().join(REPO).join("snapshots").join(COMMIT_1);
        std::fs::write(snap.join("copy.bin"), b"copied").unwrap();
        let (info, _) = scan(dir.path()).await;

        let strategy = info.delete_revisions([COMMIT_1]);

        assert_eq!(strategy.expected_freed_size, 3 + 6);
        assert!(!strategy.blobs.iter().any(|b| b.ends_with("copy.bin")));
        strategy.execute().unwrap();
    }

    #[tokio::test]
    async fn delete_files_keeps_shared_blob_refs_and_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let (info, cache) = scan(dir.path()).await;
        let repo = cache.join(REPO);

        let strategy = info.delete_files([file(&info, COMMIT_1, "a.bin"), file(&info, COMMIT_1, "b.bin")]);

        assert_eq!(strategy.expected_freed_size, 3);
        assert_eq!(strategy.blobs.iter().collect::<Vec<_>>(), [&repo.join("blobs/only1")]);
        assert_eq!(strategy.files.len(), 2);
        assert!(strategy.refs.is_empty() && strategy.snapshots.is_empty() && strategy.repos.is_empty());

        strategy.execute().unwrap();

        let snap = repo.join("snapshots").join(COMMIT_1);
        assert!(snap.is_dir());
        assert!(std::fs::read_dir(&snap).unwrap().next().is_none());
        assert!(repo.join("blobs/shared").exists());
        assert!(!repo.join("blobs/only1").exists());
        assert!(repo.join("refs/refs/pr/1").exists());
    }

    #[tokio::test]
    async fn execute_skips_paths_already_gone() {
        let dir = tempfile::tempdir().unwrap();
        write_two_revisions(dir.path());
        let (info, cache) = scan(dir.path()).await;
        let strategy = info.delete_revisions([COMMIT_1]);
        std::fs::remove_file(cache.join(REPO).join("blobs/only1")).unwrap();
        std::fs::remove_dir_all(cache.join(REPO).join("snapshots").join(COMMIT_1)).unwrap();

        strategy.execute().unwrap();
    }

    mod shared_store {
        use super::*;

        const REPO_A: &str = "models--o--a";
        const REPO_B: &str = "models--o--b";
        const SHARED_HASH: &str = "ab11111111111111111111111111111111111111111111111111111111111111";
        const ONLY_A_HASH: &str = "cd22222222222222222222222222222222222222222222222222222222222222";
        const ORPHAN_HASH: &str = "ef33333333333333333333333333333333333333333333333333333333333333";
        const C0: &str = "c000000000000000000000000000000000000000";
        const C1: &str = "c111111111111111111111111111111111111111";
        const C2: &str = "c222222222222222222222222222222222222222";

        fn store_entry(cache: &Path, hash: &str) -> PathBuf {
            cache.join("blobs").join(&hash[..2]).join(hash)
        }

        fn manifest(cache: &Path, hash: &str) -> PathBuf {
            cache.join("blobs").join(&hash[..2]).join(format!("{hash}.refs"))
        }

        fn write_store_entry(cache: &Path, hash: &str, payload: &[u8], refs: &[&str]) {
            let entry = store_entry(cache, hash);
            std::fs::create_dir_all(entry.parent().unwrap()).unwrap();
            std::fs::write(&entry, payload).unwrap();
            let lines: String = refs.iter().map(|r| format!("{r}\n")).collect();
            std::fs::write(manifest(cache, hash), lines).unwrap();
        }

        fn link_repo_blob(cache: &Path, repo: &str, etag: &str, hash: &str) {
            let blobs = cache.join(repo).join("blobs");
            std::fs::create_dir_all(&blobs).unwrap();
            symlink(format!("../../blobs/{}/{hash}", &hash[..2]), blobs.join(etag)).unwrap();
        }

        /// The layout Python `huggingface_hub` writes: two repos sharing one payload, a payload
        /// only `REPO_A` uses, and an unreferenced payload. `REPO_A` has revisions `C0`
        /// (x.bin) and `C1` (x.bin, y.bin); `REPO_B` has only `C2` (x.bin).
        fn write_python_shared_cache(cache: &Path) {
            std::fs::create_dir_all(cache.join("blobs")).unwrap();
            std::fs::write(cache.join("blobs").join(".huggingface-shared-blobs"), "1\n").unwrap();

            write_store_entry(
                cache,
                SHARED_HASH,
                b"0123456789",
                &["models--o--a/blobs/e_shared", "models--o--b/blobs/e_shared"],
            );
            write_store_entry(cache, ONLY_A_HASH, b"abcdefg", &["models--o--a/blobs/e_only_a"]);
            write_store_entry(cache, ORPHAN_HASH, b"xyz", &[]);

            link_repo_blob(cache, REPO_A, "e_shared", SHARED_HASH);
            link_repo_blob(cache, REPO_A, "e_only_a", ONLY_A_HASH);
            link_repo_blob(cache, REPO_B, "e_shared", SHARED_HASH);

            link_snapshot_file(cache, REPO_A, C0, "x.bin", "e_shared");
            link_snapshot_file(cache, REPO_A, C1, "x.bin", "e_shared");
            link_snapshot_file(cache, REPO_A, C1, "y.bin", "e_only_a");
            link_snapshot_file(cache, REPO_B, C2, "x.bin", "e_shared");

            write_ref(cache, REPO_A, "main", C1);
            write_ref(cache, REPO_B, "main", C2);
        }

        #[tokio::test]
        async fn scan_reports_repo_links_and_physical_total() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let (info, cache) = scan(dir.path()).await;

            let mut repo_ids: Vec<&str> = info.repos.iter().map(|r| r.repo_id.as_str()).collect();
            repo_ids.sort();
            assert_eq!(repo_ids, ["o/a", "o/b"]);
            assert_eq!(file(&info, C2, "x.bin").blob_path, cache.join(REPO_B).join("blobs/e_shared"));
            let size_of = |id: &str| info.repos.iter().find(|r| r.repo_id == id).unwrap().size_on_disk;
            assert_eq!(size_of("o/a"), 17);
            assert_eq!(size_of("o/b"), 10);
            assert_eq!(info.size_on_disk, 10 + 7 + 3, "shared payload once, orphan payload included");
        }

        #[tokio::test]
        async fn scan_without_marker_ignores_store() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            std::fs::remove_file(dir.path().join("blobs").join(".huggingface-shared-blobs")).unwrap();
            let (info, _) = scan(dir.path()).await;

            assert_eq!(info.repos.len(), 2);
            assert_eq!(info.size_on_disk, 17 + 10, "logical per-repo sizes without a marked store");
        }

        #[tokio::test]
        async fn delete_revision_sweeps_payload_whose_last_link_is_removed() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let (info, cache) = scan(dir.path()).await;

            let strategy = info.delete_revisions([C1]);
            assert_eq!(strategy.expected_freed_size, 7);
            strategy.execute().unwrap();

            assert!(std::fs::symlink_metadata(cache.join(REPO_A).join("blobs/e_only_a")).is_err());
            assert!(!store_entry(&cache, ONLY_A_HASH).exists());
            assert!(!manifest(&cache, ONLY_A_HASH).exists());
            assert!(store_entry(&cache, SHARED_HASH).exists());
            assert!(store_entry(&cache, ORPHAN_HASH).exists(), "deletion only sweeps payloads it unlinked");
        }

        #[tokio::test]
        async fn delete_repo_keeps_payload_another_repo_links() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let (info, cache) = scan(dir.path()).await;

            let strategy = info.delete_revisions([C2]);
            assert_eq!(strategy.expected_freed_size, 0, "the shared payload is still used by REPO_A");
            strategy.execute().unwrap();

            assert!(!cache.join(REPO_B).exists());
            assert_eq!(std::fs::read(store_entry(&cache, SHARED_HASH)).unwrap(), b"0123456789");
            assert_eq!(
                std::fs::read_to_string(manifest(&cache, SHARED_HASH)).unwrap(),
                "models--o--a/blobs/e_shared\n"
            );
        }

        #[tokio::test]
        async fn delete_every_repo_frees_shared_payload_once() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let (info, cache) = scan(dir.path()).await;

            let strategy = info.delete_revisions([C0, C1, C2]);
            assert_eq!(strategy.expected_freed_size, 10 + 7);
            strategy.execute().unwrap();

            assert!(!store_entry(&cache, SHARED_HASH).exists());
            assert!(!store_entry(&cache, ONLY_A_HASH).exists());
            assert!(store_entry(&cache, ORPHAN_HASH).exists());
            let (rescan, _) = scan(dir.path()).await;
            assert!(rescan.repos.is_empty());
            assert_eq!(rescan.size_on_disk, 3);
        }

        #[tokio::test]
        async fn delete_keeps_payload_when_manifest_is_missing() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            std::fs::remove_file(manifest(dir.path(), ONLY_A_HASH)).unwrap();
            let (info, cache) = scan(dir.path()).await;

            let strategy = info.delete_revisions([C1]);
            assert_eq!(strategy.expected_freed_size, 0);
            strategy.execute().unwrap();

            assert!(std::fs::symlink_metadata(cache.join(REPO_A).join("blobs/e_only_a")).is_err());
            assert!(store_entry(&cache, ONLY_A_HASH).exists());
        }

        #[tokio::test]
        async fn sweep_refuses_symlinked_lock() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let elsewhere = dir.path().join("elsewhere");
            std::fs::write(&elsewhere, b"").unwrap();
            let lock = dir
                .path()
                .join("blobs")
                .join(&ONLY_A_HASH[..2])
                .join(format!("{ONLY_A_HASH}.lock"));
            symlink(&elsewhere, &lock).unwrap();
            let (info, cache) = scan(dir.path()).await;

            info.delete_revisions([C1]).execute().unwrap();

            assert!(store_entry(&cache, ONLY_A_HASH).exists());
        }

        #[tokio::test]
        async fn delete_files_frees_payload_only_with_its_last_link() {
            let dir = tempfile::tempdir().unwrap();
            write_python_shared_cache(dir.path());
            let (info, cache) = scan(dir.path()).await;

            let strategy = info.delete_files([file(&info, C2, "x.bin")]);
            assert_eq!(strategy.expected_freed_size, 0);
            strategy.execute().unwrap();
            assert!(store_entry(&cache, SHARED_HASH).exists());

            let (info, _) = scan(dir.path()).await;
            let strategy = info.delete_files([file(&info, C1, "y.bin")]);
            assert_eq!(strategy.expected_freed_size, 7);
            strategy.execute().unwrap();
            assert!(!store_entry(&cache, ONLY_A_HASH).exists());
        }
    }
}
