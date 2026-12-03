//! Local folder walk and glob filtering behind [`HFRepository::upload_folder`], mirroring
//! `huggingface_hub`'s `utils/_paths.py`.
//!
//! [`HFRepository::upload_folder`]: crate::repository::HFRepository::upload_folder

use std::path::Path;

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

/// Recursively collects the files below `current` that pass `filter`, visiting each directory's
/// entries sorted by name. File symlinks are followed; directory symlinks are not descended into.
/// `relative_dir` is `current` relative to the walk root (empty for the root itself).
pub(super) fn collect_files_recursive(
    current: &Path,
    relative_dir: &str,
    repo_prefix: &str,
    filter: &PathFilter,
    operations: &mut Vec<UploadOperation>,
) -> HFResult<()> {
    let local_io = |path: &Path, source| HFError::LocalIo {
        path: path.to_path_buf(),
        source,
    };
    let mut entries = std::fs::read_dir(current)
        .and_then(|entries| entries.collect::<std::io::Result<Vec<_>>>())
        .map_err(|source| local_io(current, source))?;
    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let relative = if relative_dir.is_empty() {
            name.into_owned()
        } else {
            format!("{relative_dir}/{name}")
        };
        let file_type = entry.file_type().map_err(|source| local_io(&path, source))?;
        let is_file = if file_type.is_dir() {
            collect_files_recursive(&path, &relative, repo_prefix, filter, operations)?;
            continue;
        } else if file_type.is_symlink() {
            std::fs::metadata(&path).is_ok_and(|metadata| metadata.is_file())
        } else {
            file_type.is_file()
        };
        if is_file && filter.is_included(&relative) {
            operations.push(UploadOperation::file(format!("{repo_prefix}{relative}"), path));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(root: &Path, prefix: &str, filter: &PathFilter) -> Vec<String> {
        let mut operations = Vec::new();
        collect_files_recursive(root, "", prefix, filter, &mut operations).unwrap();
        operations.into_iter().map(|operation| operation.path_in_repo).collect()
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
        assert_eq!(walk(dir.path(), "", &filter), ["keep.txt"]);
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
        assert_eq!(walk(dir.path(), "data/", &filter), ["data/a/b/c.txt", "data/a/z.txt", "data/a.txt", "data/b.txt"]);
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
        assert_eq!(walk(dir.path(), "", &filter), ["link.txt"]);
    }

    #[test]
    fn walk_io_error_names_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        let mut operations = Vec::new();
        let err = collect_files_recursive(&missing, "", "", &PathFilter::new(None, None).unwrap(), &mut operations)
            .unwrap_err();
        assert!(matches!(&err, HFError::LocalIo { path, .. } if path == &missing), "{err}");
    }
}
