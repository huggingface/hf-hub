//! Local folder walk and glob filtering behind [`HFRepository::upload_folder`], mirroring
//! `huggingface_hub`'s `utils/_paths.py`.
//!
//! [`HFRepository::upload_folder`]: crate::repository::HFRepository::upload_folder

use std::fs::DirEntry;
use std::io::ErrorKind;
use std::path::Path;

use futures::Stream;
use globset::{Glob, GlobSet, GlobSetBuilder};

use crate::error::{HFError, HFResult};
use crate::repository::UploadOperation;

/// Always ignored by `upload_folder`, like `huggingface_hub`'s `DEFAULT_IGNORE_PATTERNS`.
const DEFAULT_IGNORE_PATTERNS: [&str; 8] = [
    ".git",
    ".git/*",
    "*/.git",
    "**/.git/**",
    ".cache/huggingface",
    ".cache/huggingface/*",
    "*/.cache/huggingface",
    "**/.cache/huggingface/**",
];

/// Compiles `patterns` with `huggingface_hub`'s `filter_repo_objects` rules: backslashes are path
/// separators and a trailing `/` matches everything below that directory.
pub(super) fn compile_patterns<'a>(patterns: impl IntoIterator<Item = &'a str>) -> HFResult<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        let mut normalized = pattern.replace('\\', "/");
        if normalized.ends_with('/') {
            normalized.push('*');
        }
        let glob = Glob::new(&normalized)
            .map_err(|e| HFError::InvalidParameter(format!("invalid glob pattern {pattern:?}: {e}")))?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|e| HFError::InvalidParameter(format!("invalid glob patterns: {e}")))
}

/// Allow/ignore filter for `folder_path`-relative paths. The default ignore patterns always apply.
pub(super) struct PathFilter {
    allow: Option<GlobSet>,
    ignore: GlobSet,
}

impl PathFilter {
    pub(super) fn new(allow_patterns: Option<&[String]>, ignore_patterns: Option<&[String]>) -> HFResult<Self> {
        let allow = allow_patterns
            .map(|patterns| compile_patterns(patterns.iter().map(String::as_str)))
            .transpose()?;
        let ignore = compile_patterns(
            ignore_patterns
                .unwrap_or_default()
                .iter()
                .map(String::as_str)
                .chain(DEFAULT_IGNORE_PATTERNS),
        )?;
        Ok(Self { allow, ignore })
    }

    pub(super) fn is_included(&self, relative_path: &str) -> bool {
        self.allow.as_ref().is_none_or(|allow| allow.is_match(relative_path)) && !self.ignore.is_match(relative_path)
    }
}

/// Repository prefix (empty, or ending in `/`) for a user-supplied `path_in_repo`: surrounding
/// slashes are stripped and `.` means the repository root.
pub(super) fn repo_prefix(path_in_repo: Option<&str>) -> String {
    match path_in_repo.unwrap_or_default().trim_matches('/') {
        "" | "." => String::new(),
        trimmed => format!("{trimmed}/"),
    }
}

pub(super) fn ensure_directory(folder_path: &Path) -> HFResult<()> {
    match std::fs::metadata(folder_path) {
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => Err(HFError::InvalidParameter(format!("folder_path {} is not a directory", folder_path.display()))),
        Err(e) => Err(HFError::InvalidParameter(format!(
            "folder_path {} is not an accessible directory: {e}",
            folder_path.display()
        ))),
    }
}

/// Files handed to the upload pipeline per blocking walk step.
const WALK_CHUNK_SIZE: usize = 256;

/// How a walk step ended.
enum ChunkEnd {
    More,
    Done,
    Failed(HFError),
}

/// Files found by one blocking walk step.
struct WalkChunk {
    operations: Vec<UploadOperation>,
    end: ChunkEnd,
}

/// One directory being walked: its path relative to the walk root (empty for the root) and its
/// remaining entries, sorted by name.
struct DirFrame {
    relative_dir: String,
    /// Whether `relative_dir` is the exact (UTF-8) path rather than a lossy rendering of it.
    exact: bool,
    entries: std::vec::IntoIter<DirEntry>,
}

/// Depth-first folder walk over an explicit directory stack, visiting each directory's entries
/// sorted by name. File symlinks are followed; directory symlinks are not descended into. Entries
/// removed while the walk runs are skipped.
pub(super) struct FolderWalker {
    repo_prefix: String,
    filter: PathFilter,
    stack: Vec<DirFrame>,
    peeked: Option<UploadOperation>,
}

impl FolderWalker {
    /// Checks that `root` is a directory and reads its entries. Blocking.
    pub(super) fn new(root: &Path, repo_prefix: String, filter: PathFilter) -> HFResult<Self> {
        ensure_directory(root)?;
        let entries = read_sorted_dir(root).map_err(|source| local_io(root, source))?;
        Ok(Self {
            repo_prefix,
            filter,
            stack: vec![DirFrame {
                relative_dir: String::new(),
                exact: true,
                entries,
            }],
            peeked: None,
        })
    }

    /// Streams the walk's files. Each poll that finds no buffered file runs one blocking step that
    /// walks the next [`WALK_CHUNK_SIZE`] files, so no blocking thread is held between steps, the
    /// walk stops when the stream is dropped, and the end of the walk is known with its last chunk.
    pub(super) fn into_stream(self) -> impl Stream<Item = HFResult<UploadOperation>> + Send + 'static {
        stream_chunks(self, |walker| walker.next_chunk(WALK_CHUNK_SIZE))
    }

    fn next_file(&mut self) -> HFResult<Option<UploadOperation>> {
        while let Some(frame) = self.stack.last_mut() {
            let Some(entry) = frame.entries.next() else {
                self.stack.pop();
                continue;
            };
            let name = entry.file_name();
            let exact = frame.exact && name.to_str().is_some();
            let name = name.to_string_lossy();
            let relative = if frame.relative_dir.is_empty() {
                name.into_owned()
            } else {
                format!("{}/{name}", frame.relative_dir)
            };
            let path = entry.path();
            let file_type = match entry.file_type() {
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    tracing::debug!(path = %path.display(), "skipping entry removed during folder walk");
                    continue;
                },
                file_type => file_type.map_err(|source| local_io(&path, source))?,
            };
            if file_type.is_dir() {
                if is_default_ignored_dir(&relative) {
                    continue;
                }
                match read_sorted_dir(&path) {
                    Ok(entries) => self.stack.push(DirFrame {
                        relative_dir: relative,
                        exact,
                        entries,
                    }),
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        tracing::debug!(path = %path.display(), "skipping directory removed during folder walk");
                    },
                    Err(source) => return Err(local_io(&path, source)),
                }
                continue;
            }
            let is_file = if file_type.is_symlink() {
                std::fs::metadata(&path).is_ok_and(|metadata| metadata.is_file())
            } else {
                file_type.is_file()
            };
            if is_file && self.filter.is_included(&relative) {
                if !exact {
                    return Err(HFError::InvalidParameter(format!(
                        "cannot upload {}: its path is not valid UTF-8",
                        path.display()
                    )));
                }
                return Ok(Some(UploadOperation::file(format!("{}{relative}", self.repo_prefix), path)));
            }
        }
        Ok(None)
    }

    /// Walks up to `limit` files, plus one look-ahead file kept for the next chunk so that the
    /// chunk ending the walk reports [`ChunkEnd::Done`].
    fn next_chunk(&mut self, limit: usize) -> WalkChunk {
        let mut operations = Vec::with_capacity(limit + 1);
        operations.extend(self.peeked.take());
        let end = loop {
            if operations.len() > limit {
                self.peeked = operations.pop();
                break ChunkEnd::More;
            }
            match self.next_file() {
                Ok(Some(operation)) => operations.push(operation),
                Ok(None) => break ChunkEnd::Done,
                Err(e) => break ChunkEnd::Failed(e),
            }
        };
        WalkChunk { operations, end }
    }
}

/// Directories whose every file the default ignore patterns exclude, so the walk skips them whole.
fn is_default_ignored_dir(relative_dir: &str) -> bool {
    let (parent, name) = relative_dir.rsplit_once('/').unwrap_or(("", relative_dir));
    name == ".git" || (name == "huggingface" && parent.rsplit('/').next() == Some(".cache"))
}

fn local_io(path: &Path, source: std::io::Error) -> HFError {
    HFError::LocalIo {
        path: path.to_path_buf(),
        source,
    }
}

fn read_sorted_dir(path: &Path) -> std::io::Result<std::vec::IntoIter<DirEntry>> {
    let mut entries = std::fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    Ok(entries.into_iter())
}

/// Pull-based stream over `source`: buffered files are yielded first, and only once the buffer is
/// empty does the next poll run `next_chunk` on the blocking pool. A walk error is yielded after the
/// files that preceded it, and a panicked step becomes an error instead of truncating the stream.
fn stream_chunks<S: Send + 'static>(
    source: S,
    next_chunk: fn(&mut S) -> WalkChunk,
) -> impl Stream<Item = HFResult<UploadOperation>> + Send + 'static {
    let initial = (Some(source), Vec::new().into_iter(), None::<HFError>);
    futures::stream::unfold(initial, move |(mut source, mut buffered, mut error)| async move {
        loop {
            if let Some(operation) = buffered.next() {
                return Some((Ok(operation), (source, buffered, error)));
            }
            if let Some(err) = error.take() {
                return Some((Err(err), (None, buffered, None)));
            }
            let mut walker = source.take()?;
            let step = tokio::task::spawn_blocking(move || {
                let chunk = next_chunk(&mut walker);
                (walker, chunk)
            })
            .await;
            match step {
                Ok((walker, chunk)) => {
                    buffered = chunk.operations.into_iter();
                    match chunk.end {
                        ChunkEnd::More => source = Some(walker),
                        ChunkEnd::Done => {},
                        ChunkEnd::Failed(err) => error = Some(err),
                    }
                },
                Err(e) => error = Some(HFError::Other(format!("folder walk task failed: {e}"))),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures::StreamExt;

    use super::*;

    fn walk(root: &Path, prefix: &str, filter: PathFilter) -> Vec<String> {
        let mut walker = FolderWalker::new(root, prefix.to_string(), filter).unwrap();
        let mut paths = Vec::new();
        while let Some(operation) = walker.next_file().unwrap() {
            paths.push(operation.path_in_repo);
        }
        paths
    }

    fn patterns(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn default_ignore_patterns_always_apply() {
        let dir = tempfile::tempdir().unwrap();
        for path in [
            ".git/config",
            "sub/.git/HEAD",
            ".cache/huggingface/x",
            "sub/.cache/huggingface/y",
            "keep.txt",
        ] {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
        let filter = PathFilter::new(None, Some(&patterns(&["*.log"]))).unwrap();
        assert_eq!(walk(dir.path(), "", filter), ["keep.txt"]);
    }

    #[test]
    fn entries_are_sorted_and_prefixed() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["b.txt", "a/z.txt", "a.txt", "a/b/c.txt"] {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
        let filter = PathFilter::new(None, None).unwrap();
        assert_eq!(walk(dir.path(), "data/", filter), ["data/a/b/c.txt", "data/a/z.txt", "data/a.txt", "data/b.txt"]);
    }

    #[test]
    fn trailing_slash_and_backslash_patterns() {
        let filter = PathFilter::new(Some(&patterns(&["data/", "docs\\*.md"])), None).unwrap();
        assert!(filter.is_included("data/a/b.bin"));
        assert!(filter.is_included("docs/readme.md"));
        assert!(!filter.is_included("data"));
        assert!(!filter.is_included("other.txt"));
    }

    #[test]
    fn invalid_pattern_names_the_pattern() {
        let err = PathFilter::new(Some(&patterns(&["a[b"])), None).err().unwrap();
        assert!(matches!(&err, HFError::InvalidParameter(message) if message.contains("\"a[b\"")), "{err}");
    }

    #[test]
    fn repo_prefix_strips_slashes() {
        assert_eq!(repo_prefix(None), "");
        assert_eq!(repo_prefix(Some("/")), "");
        assert_eq!(repo_prefix(Some(".")), "");
        assert_eq!(repo_prefix(Some("/a/b/")), "a/b/");
    }

    #[test]
    fn ensure_directory_rejects_files_and_missing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, b"x").unwrap();
        assert!(ensure_directory(dir.path()).is_ok());
        assert!(matches!(ensure_directory(&file), Err(HFError::InvalidParameter(_))));
        assert!(matches!(ensure_directory(&dir.path().join("missing")), Err(HFError::InvalidParameter(_))));
    }

    #[cfg(unix)]
    #[test]
    fn follows_file_symlinks_but_not_directory_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("target.txt"), b"x").unwrap();
        std::fs::create_dir(outside.path().join("dir")).unwrap();
        std::fs::write(outside.path().join("dir/inner.txt"), b"x").unwrap();
        std::os::unix::fs::symlink(outside.path().join("target.txt"), dir.path().join("link.txt")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("dir"), dir.path().join("linked_dir")).unwrap();
        std::os::unix::fs::symlink(dir.path(), dir.path().join("loop")).unwrap();
        std::os::unix::fs::symlink(dir.path().join("missing"), dir.path().join("dangling")).unwrap();
        let filter = PathFilter::new(None, None).unwrap();
        assert_eq!(walk(dir.path(), "", filter), ["link.txt"]);
    }

    fn try_walk(root: &Path, filter: PathFilter) -> HFResult<Vec<String>> {
        let mut walker = FolderWalker::new(root, String::new(), filter)?;
        let mut paths = Vec::new();
        while let Some(operation) = walker.next_file()? {
            paths.push(operation.path_in_repo);
        }
        Ok(paths)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn non_utf8_file_name_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join(std::ffi::OsStr::from_bytes(b"bad\xff.txt")), b"x").unwrap();
        let result = try_walk(dir.path(), PathFilter::new(None, None).unwrap());
        assert!(
            matches!(&result, Err(HFError::InvalidParameter(message)) if message.contains("bad") && message.contains("UTF-8")),
            "{result:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn non_utf8_names_of_filtered_out_files_are_ignored() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let bad_dir = dir.path().join(std::ffi::OsStr::from_bytes(b"cache\xff"));
        std::fs::create_dir(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("x.tmp"), b"x").unwrap();
        std::fs::write(dir.path().join(std::ffi::OsStr::from_bytes(b"bad\xff.tmp")), b"x").unwrap();
        std::fs::write(dir.path().join("keep.txt"), b"x").unwrap();
        let filter = PathFilter::new(None, Some(&patterns(&["*.tmp"]))).unwrap();
        assert_eq!(try_walk(dir.path(), filter).unwrap(), ["keep.txt"]);
    }

    #[cfg(unix)]
    #[test]
    fn default_ignored_directories_are_not_descended() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let git_objects = dir.path().join(".git/objects");
        let hf_cache = dir.path().join("sub/.cache/huggingface");
        for locked in [&git_objects, &hf_cache] {
            std::fs::create_dir_all(locked).unwrap();
            std::fs::write(locked.join("x"), b"x").unwrap();
        }
        std::fs::write(dir.path().join("keep.txt"), b"x").unwrap();
        if !make_unreadable(&git_objects) || !make_unreadable(&hf_cache) {
            return;
        }
        let result = try_walk(dir.path(), PathFilter::new(None, None).unwrap());
        for locked in [&git_objects, &hf_cache] {
            std::fs::set_permissions(locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert_eq!(result.unwrap(), ["keep.txt"]);
    }

    /// Makes `path` unreadable, returning false when that has no effect (e.g., when running as root).
    #[cfg(unix)]
    fn make_unreadable(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::read_dir(path).is_err()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn walk_io_error_follows_earlier_files_and_names_the_path() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), b"x").unwrap();
        std::fs::write(dir.path().join("b.txt"), b"x").unwrap();
        let locked = dir.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("c.txt"), b"x").unwrap();
        if !make_unreadable(&locked) {
            return;
        }
        let walker = FolderWalker::new(dir.path(), String::new(), PathFilter::new(None, None).unwrap()).unwrap();
        let items: Vec<_> = walker.into_stream().collect().await;
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(items.len(), 3, "{items:?}");
        assert_eq!(items[0].as_ref().unwrap().path_in_repo, "a.txt");
        assert_eq!(items[1].as_ref().unwrap().path_in_repo, "b.txt");
        assert!(matches!(&items[2], Err(HFError::LocalIo { path, .. }) if path == &locked), "{:?}", items[2]);
    }

    #[test]
    fn missing_root_is_invalid_parameter() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        let err = FolderWalker::new(&missing, String::new(), PathFilter::new(None, None).unwrap())
            .err()
            .unwrap();
        assert!(
            matches!(&err, HFError::InvalidParameter(message) if message.contains(&*missing.to_string_lossy())),
            "{err}"
        );
    }

    #[test]
    fn directory_removed_during_walk_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a.txt", "b/inner.txt", "c.txt"] {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
        let mut walker = FolderWalker::new(dir.path(), String::new(), PathFilter::new(None, None).unwrap()).unwrap();
        assert_eq!(walker.next_file().unwrap().unwrap().path_in_repo, "a.txt");
        std::fs::remove_dir_all(dir.path().join("b")).unwrap();
        assert_eq!(walker.next_file().unwrap().unwrap().path_in_repo, "c.txt");
        assert!(walker.next_file().unwrap().is_none());
    }

    fn chunk_paths(chunk: &WalkChunk) -> Vec<&str> {
        chunk
            .operations
            .iter()
            .map(|operation| operation.path_in_repo.as_str())
            .collect()
    }

    #[test]
    fn chunks_keep_walk_order_and_last_full_chunk_reports_done() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/1.txt", "a/2.txt", "b.txt", "c/3.txt"] {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
        let mut walker = FolderWalker::new(dir.path(), String::new(), PathFilter::new(None, None).unwrap()).unwrap();
        let first = walker.next_chunk(2);
        assert_eq!(chunk_paths(&first), ["a/1.txt", "a/2.txt"]);
        assert!(matches!(first.end, ChunkEnd::More));
        let second = walker.next_chunk(2);
        assert_eq!(chunk_paths(&second), ["b.txt", "c/3.txt"]);
        assert!(matches!(second.end, ChunkEnd::Done));
    }

    fn operations(range: std::ops::Range<usize>) -> Vec<UploadOperation> {
        range
            .map(|index| UploadOperation::bytes(format!("f{index}"), b"x".as_slice()))
            .collect()
    }

    #[tokio::test]
    async fn error_after_n_files_yields_them_in_order_then_the_error() {
        let chunks = std::collections::VecDeque::from([
            WalkChunk {
                operations: operations(0..3),
                end: ChunkEnd::More,
            },
            WalkChunk {
                operations: operations(3..5),
                end: ChunkEnd::Failed(HFError::Other("walk broke".to_string())),
            },
        ]);
        let items: Vec<_> = stream_chunks(chunks, |chunks| {
            chunks.pop_front().unwrap_or(WalkChunk {
                operations: Vec::new(),
                end: ChunkEnd::Done,
            })
        })
        .collect()
        .await;
        let paths: Vec<&str> = items[..5]
            .iter()
            .map(|item| item.as_ref().unwrap().path_in_repo.as_str())
            .collect();
        assert_eq!(paths, ["f0", "f1", "f2", "f3", "f4"]);
        assert_eq!(items.len(), 6);
        assert!(matches!(&items[5], Err(HFError::Other(message)) if message == "walk broke"));
    }

    #[tokio::test]
    async fn panicking_walk_step_yields_an_error() {
        let items: Vec<_> = stream_chunks((), |_| panic!("walk step panicked")).collect().await;
        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], Err(HFError::Other(message)) if message.contains("folder walk task failed")));
    }

    struct CountingWalker {
        walker: FolderWalker,
        chunks: Arc<AtomicUsize>,
    }

    fn many_files(dirs: usize, files_per_dir: usize) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for dir_index in 0..dirs {
            let sub = dir.path().join(format!("d{dir_index:02}"));
            std::fs::create_dir(&sub).unwrap();
            for file_index in 0..files_per_dir {
                std::fs::write(sub.join(format!("f{file_index:03}")), b"x").unwrap();
            }
        }
        dir
    }

    #[tokio::test]
    async fn dropping_the_stream_stops_the_walk() {
        let dir = many_files(8, 128);
        let chunks = Arc::new(AtomicUsize::new(0));
        let source = CountingWalker {
            walker: FolderWalker::new(dir.path(), String::new(), PathFilter::new(None, None).unwrap()).unwrap(),
            chunks: chunks.clone(),
        };
        let mut stream = Box::pin(stream_chunks(source, |source| {
            source.chunks.fetch_add(1, Ordering::SeqCst);
            source.walker.next_chunk(WALK_CHUNK_SIZE)
        }));
        assert_eq!(stream.next().await.unwrap().unwrap().path_in_repo, "d00/f000");
        drop(stream);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(chunks.load(Ordering::SeqCst), 1, "walked beyond the first of {} chunks", 8 * 128 / WALK_CHUNK_SIZE);
    }

    #[test]
    fn consumer_using_the_blocking_pool_does_not_deadlock_the_walk() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_time()
            .build()
            .unwrap();
        let dir = many_files(3, 300);
        let walked = runtime.block_on(async {
            let walker = FolderWalker::new(dir.path(), String::new(), PathFilter::new(None, None).unwrap()).unwrap();
            let consume = async {
                let mut stream = Box::pin(walker.into_stream());
                let mut count = 0;
                while let Some(operation) = stream.next().await {
                    let operation = operation.unwrap();
                    tokio::task::spawn_blocking(move || operation.path_in_repo.len()).await.unwrap();
                    count += 1;
                }
                count
            };
            tokio::time::timeout(std::time::Duration::from_secs(30), consume)
                .await
                .expect("walk and consumer deadlocked on the blocking pool")
        });
        assert_eq!(walked, 900);
    }
}
