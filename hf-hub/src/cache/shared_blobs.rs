//! Read and garbage-collect the shared-blob store written by Python `huggingface_hub`
//! (`utils/_shared_blobs.py`).
//!
//! Xet payloads are stored once at `<cache>/blobs/<hash[:2]>/<hash>`. A repo's
//! `blobs/<etag>` is a relative symlink into the store, and `<hash>.refs` lists every
//! `<repo_folder>/blobs/<etag>` linked to the payload, one per line. The manifest is only a
//! hint: a line counts only while that path is still a symlink resolving to the payload.
//! Missing, invalid or unreadable metadata is never grounds for deleting a payload.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const STORE_DIR_NAME: &str = "blobs";
const MARKER_NAME: &str = ".huggingface-shared-blobs";
const LAYOUT_VERSION: &str = "1";
const MANIFEST_SUFFIX: &str = ".refs";
const LOCK_SUFFIX: &str = ".lock";
const REPO_TYPE_PREFIXES: [&str; 4] = ["datasets--", "spaces--", "models--", "kernels--"];

pub(crate) fn store_dir(cache_dir: &Path) -> PathBuf {
    cache_dir.join(STORE_DIR_NAME)
}

/// Whether `cache_dir` holds a marked store of a supported layout version.
pub(crate) fn is_marked(cache_dir: &Path) -> bool {
    let store = store_dir(cache_dir);
    let marker = store.join(MARKER_NAME);
    if !is_directory(&store) || !is_regular_file(&marker) {
        return false;
    }
    std::fs::read_to_string(&marker).is_ok_and(|content| content == format!("{LAYOUT_VERSION}\n"))
}

fn is_regular_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
}

fn is_directory(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_dir())
}

fn is_xet_hash(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Lexical normalization, like Python's `os.path.abspath` on an absolute path: removes `.`
/// and resolves `..` without touching the filesystem.
pub(crate) fn normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {},
            Component::ParentDir => {
                normalized.pop();
            },
            other => normalized.push(other),
        }
    }
    normalized
}

fn normal_parts(path: &Path) -> Option<Vec<&str>> {
    path.components()
        .map(|c| match c {
            Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect()
}

/// `blob_path` relative to `cache_dir`, if it has the `<type>s--<name>/blobs/<etag>` shape.
fn relative_blob_path(blob_path: &Path, cache_dir: &Path) -> Option<String> {
    let relative = normalize(blob_path).strip_prefix(normalize(cache_dir)).ok()?.to_path_buf();
    let parts = normal_parts(&relative)?;
    let [repo_folder, "blobs", etag] = parts.as_slice() else {
        return None;
    };
    let is_repo_folder = REPO_TYPE_PREFIXES
        .iter()
        .any(|prefix| repo_folder.strip_prefix(prefix).is_some_and(|rest| !rest.is_empty()));
    if !is_repo_folder || etag.is_empty() {
        return None;
    }
    let joined = format!("{repo_folder}/blobs/{etag}");
    (!joined.contains(['\n', '\r'])).then_some(joined)
}

/// The store entry `blob_path` links to, if it is a managed shared symlink: a repo-level
/// `blobs/<etag>` symlink whose target is lexically `<store>/<hash[:2]>/<hash>`. A missing
/// link is `Ok(None)`; other I/O errors are returned.
fn raw_target(blob_path: &Path, cache_dir: &Path) -> std::io::Result<Option<PathBuf>> {
    if relative_blob_path(blob_path, cache_dir).is_none() {
        return Ok(None);
    }
    let link_target = match std::fs::symlink_metadata(blob_path) {
        Ok(meta) if !meta.file_type().is_symlink() => return Ok(None),
        Ok(_) => match std::fs::read_link(blob_path) {
            Ok(target) => target,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        },
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let normalized_blob_path = normalize(blob_path);
    let target = match normalized_blob_path.parent() {
        Some(parent) if link_target.is_relative() => normalize(&parent.join(link_target)),
        _ => normalize(&link_target),
    };
    let store = store_dir(cache_dir);
    let Ok(relative) = target.strip_prefix(normalize(&store)) else {
        return Ok(None);
    };
    let Some(parts) = normal_parts(relative) else {
        return Ok(None);
    };
    let [prefix, hash] = parts.as_slice() else {
        return Ok(None);
    };
    if !is_xet_hash(hash) || !hash.starts_with(prefix) || prefix.len() != 2 {
        return Ok(None);
    }
    Ok(Some(store.join(prefix).join(hash)))
}

/// The store entry `blob_path` links to, if it is a valid shared symlink and the entry is a
/// regular file. Callers check [`is_marked`] once before resolving many blobs.
pub(crate) fn target(blob_path: &Path, cache_dir: &Path) -> Option<PathBuf> {
    raw_target(blob_path, cache_dir)
        .ok()
        .flatten()
        .filter(|entry| is_regular_file(entry))
}

fn sibling_with_suffix(entry: &Path, suffix: &str) -> PathBuf {
    let mut name = entry.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    entry.with_file_name(name)
}

/// Manifest lines that are still valid references to `entry`. `None` when the references
/// can't be checked: the manifest is missing or unreadable, or checking a line fails.
fn read_valid_references(entry: &Path, cache_dir: &Path) -> Option<HashSet<PathBuf>> {
    let manifest = sibling_with_suffix(entry, MANIFEST_SUFFIX);
    if !is_regular_file(&manifest) {
        return None;
    }
    let content = std::fs::read_to_string(&manifest).ok()?;
    let cache_dir = normalize(cache_dir);
    let mut references = HashSet::new();
    for line in content.lines() {
        let relative = Path::new(line);
        if relative.is_absolute() || relative.components().any(|c| c == Component::ParentDir) {
            continue;
        }
        let candidate = cache_dir.join(relative);
        if relative_blob_path(&candidate, &cache_dir).is_none() {
            continue;
        }
        if raw_target(&candidate, &cache_dir).ok()?.as_deref() == Some(entry) {
            references.insert(candidate);
        }
    }
    Some(references)
}

/// Bytes freed for `entry` if every link in `blob_paths_to_delete` is removed: its size when
/// all of its valid references are among them, otherwise 0.
pub(crate) fn expected_freed_size(entry: &Path, blob_paths_to_delete: &HashSet<PathBuf>, cache_dir: &Path) -> u64 {
    let Some(references) = read_valid_references(entry, cache_dir) else {
        return 0;
    };
    if references.is_empty() || !references.is_subset(blob_paths_to_delete) {
        return 0;
    }
    std::fs::symlink_metadata(entry)
        .ok()
        .filter(|meta| meta.is_file())
        .map_or(0, |meta| meta.len())
}

/// Every valid payload path in the store of `cache_dir`, referenced or not.
pub(crate) fn store_blob_paths(cache_dir: &Path) -> Vec<PathBuf> {
    if !is_marked(cache_dir) {
        return Vec::new();
    }
    let Ok(prefix_dirs) = std::fs::read_dir(store_dir(cache_dir)) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for prefix_dir in prefix_dirs.flatten() {
        let prefix_name = prefix_dir.file_name();
        let Some(prefix) = prefix_name.to_str() else {
            continue;
        };
        let is_prefix = prefix.len() == 2 && prefix.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if !is_prefix || !is_directory(&prefix_dir.path()) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(prefix_dir.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let is_payload = entry
                .file_name()
                .to_str()
                .is_some_and(|name| is_xet_hash(name) && name.starts_with(prefix));
            if is_payload && is_regular_file(&path) {
                paths.push(path);
            }
        }
    }
    paths
}

/// Deletes `entry` if its manifest has no remaining valid reference, returning the bytes
/// removed; otherwise rewrites the manifest with only the valid references. Runs under the
/// entry's `<hash>.lock`, the same `flock` Python takes.
pub(crate) fn sweep(entry: &Path, cache_dir: &Path) -> u64 {
    let entry = normalize(entry);
    let cache_dir = normalize(cache_dir);
    let Ok(relative) = entry.strip_prefix(store_dir(&cache_dir)) else {
        return 0;
    };
    let is_entry = normal_parts(relative).is_some_and(|parts| {
        matches!(parts.as_slice(), [prefix, hash] if is_xet_hash(hash) && hash.starts_with(prefix) && prefix.len() == 2)
    });
    if !is_marked(&cache_dir) || !is_entry {
        return 0;
    }
    match try_sweep(&entry, &cache_dir) {
        Ok(freed) => freed,
        Err(e) => {
            tracing::debug!(entry = %entry.display(), error = %e, "could not collect shared blob");
            0
        },
    }
}

fn try_sweep(entry: &Path, cache_dir: &Path) -> std::io::Result<u64> {
    let lock = open_lock(&sibling_with_suffix(entry, LOCK_SUFFIX))?;
    lock.lock()?;

    let Some(references) = read_valid_references(entry, cache_dir) else {
        return Ok(0);
    };
    let manifest = sibling_with_suffix(entry, MANIFEST_SUFFIX);
    if !references.is_empty() {
        rewrite_manifest(&manifest, &references, cache_dir)?;
        return Ok(0);
    }
    if !is_regular_file(entry) {
        return Ok(0);
    }
    let size = std::fs::symlink_metadata(entry)?.len();
    std::fs::remove_file(entry)?;
    match std::fs::remove_file(&manifest) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
        _ => {},
    }
    Ok(size)
}

/// Opens the lock file without following a symlink and only if it is a regular file, so a
/// planted link can't redirect it. Made world-writable like Python's, so every user of a
/// shared cache can take the same lock.
fn open_lock(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW).mode(0o666);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("Shared blob lock is not a regular file: '{}'", path.display()),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Fails when another user owns the file; whoever created it already set the mode.
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o666));
    }
    Ok(file)
}

fn rewrite_manifest(manifest: &Path, references: &HashSet<PathBuf>, cache_dir: &Path) -> std::io::Result<()> {
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut sorted: Vec<&PathBuf> = references.iter().collect();
    sorted.sort();
    let mut content = String::new();
    for reference in sorted {
        let Some(relative) = relative_blob_path(reference, cache_dir) else {
            continue;
        };
        content.push_str(&relative);
        content.push('\n');
    }

    let tmp_suffix = format!(".{}.{}.tmp", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    let tmp = sibling_with_suffix(manifest, &tmp_suffix);
    let result = (|| {
        let mut file = File::create(&tmp)?;
        file.write_all(content.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o666))?;
        }
        file.sync_all()?;
        std::fs::rename(&tmp, manifest)
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}
