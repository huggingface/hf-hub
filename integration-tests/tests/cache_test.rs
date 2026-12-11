//! Integration tests for the file system cache.
//!
//! Tests require HF_TOKEN and network access, skip if not set.
//! Interop tests additionally require python3, skip if not found.
//!
//! Run: HF_TOKEN=hf_xxx cargo test -p hf-hub --test cache_test

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use futures::StreamExt;
use hf_hub::cache::{CachedFileInfo, CachedRepoInfo, DeleteCacheStrategy, HFCacheInfo};
use hf_hub::repository::RepoTreeEntry;
use hf_hub::{HFClient, HFClientBuilder, HFError};
use integration_tests::test_utils::*;
use serde_json::{Value, json};
use serial_test::serial;

fn api() -> Option<HFClient> {
    if is_ci() {
        let token = resolve_prod_token()?;
        Some(
            HFClientBuilder::new()
                .token(token)
                .endpoint(PROD_ENDPOINT)
                .build()
                .expect("Failed to create HFClient"),
        )
    } else {
        let token = local_token()?;
        Some(HFClientBuilder::new().token(token).build().expect("Failed to create HFClient"))
    }
}

fn api_with_cache(cache_dir: &Path) -> HFClient {
    if is_ci() {
        let token = std::env::var(HF_PROD_TOKEN).expect("HF_PROD_TOKEN required in CI for prod repo tests");
        HFClientBuilder::new()
            .token(token)
            .endpoint(PROD_ENDPOINT)
            .cache_dir(cache_dir)
            .build()
            .expect("Failed to create HFClient")
    } else {
        let mut builder = HFClientBuilder::new().cache_dir(cache_dir);
        if let Some(token) = local_token() {
            builder = builder.token(token);
        }
        builder.build().expect("Failed to create HFClient")
    }
}

const TEST_MODEL_PARTS: (&str, &str) = ("hf-internal-testing", "tiny-gemma3");
const TEST_MODEL_REPO_ID: &str = "hf-internal-testing/tiny-gemma3";
const TEST_DATASET_PARTS: (&str, &str) = ("hf-internal-testing", "cats_vs_dogs_sample");
const TEST_DATASET_REPO_ID: &str = "hf-internal-testing/cats_vs_dogs_sample";
const TEST_MODEL_CACHE_FRAGMENT: &str = "hf-internal-testing--tiny-gemma3";
const TEST_DATASET_CACHE_FRAGMENT: &str = "datasets--hf-internal-testing--cats_vs_dogs_sample";

fn find_repo_folder(cache_dir: &Path, name_fragment: &str) -> PathBuf {
    std::fs::read_dir(cache_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains(name_fragment))
        .unwrap_or_else(|| panic!("repo folder containing '{name_fragment}' not found in {}", cache_dir.display()))
        .path()
}

fn find_single_blob(cache_dir: &Path, repo_name_fragment: &str) -> PathBuf {
    let repo_folder = find_repo_folder(cache_dir, repo_name_fragment);
    let blobs_dir = repo_folder.join("blobs");
    let blob = std::fs::read_dir(&blobs_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .next()
        .unwrap_or_else(|| panic!("no blobs found in {}", blobs_dir.display()));
    blob.path()
}

fn walk_find(dir: &Path, filename: &str) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&d) {
            for entry in entries.filter_map(|e| e.ok()) {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.file_name().map(|n| n == filename).unwrap_or(false) {
                    return true;
                }
            }
        }
    }
    false
}

fn list_files_recursive(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&d) {
            for entry in entries.filter_map(|e| e.ok()) {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let rel = p.strip_prefix(dir).unwrap_or(&p);
                    files.push(rel.to_string_lossy().to_string());
                }
            }
        }
    }
    files
}

// =============================================================================
// Cache-mode download tests
// =============================================================================

#[tokio::test]
async fn test_download_file_to_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    assert!(path.exists());
    let content = std::fs::read_to_string(&path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert!(json.get("model_type").is_some());
    assert!(path.to_string_lossy().contains("snapshots"));

    let repo_folder = std::fs::read_dir(cache_dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains(TEST_MODEL_CACHE_FRAGMENT))
        .expect("repo folder not found");
    let blobs_dir = repo_folder.path().join("blobs");
    assert!(blobs_dir.exists());
    let blob_count = std::fs::read_dir(&blobs_dir).unwrap().count();
    assert_eq!(blob_count, 1);
}

#[tokio::test]
async fn test_download_file_cache_hit() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let path1 = repo.download_file().filename("config.json").send().await.unwrap();
    let path2 = repo.download_file().filename("config.json").send().await.unwrap();
    assert_eq!(path1, path2);
}

#[tokio::test]
async fn test_download_file_local_files_only_miss() {
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let result = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .local_files_only(true)
        .send()
        .await;
    assert!(matches!(result, Err(HFError::LocalEntryNotFound { .. })));
}

#[tokio::test]
async fn test_download_file_local_files_only_hit() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let path1 = repo.download_file().filename("config.json").send().await.unwrap();

    let path2 = repo
        .download_file()
        .filename("config.json")
        .local_files_only(true)
        .send()
        .await
        .unwrap();
    assert_eq!(path1, path2);
}

#[cfg(not(windows))]
#[tokio::test]
async fn test_download_file_cache_symlink_structure() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let meta = std::fs::symlink_metadata(&path).unwrap();
    assert!(meta.file_type().is_symlink());
    let target = std::fs::read_link(&path).unwrap();
    assert!(target.to_string_lossy().contains("blobs"));
}

#[tokio::test]
async fn test_snapshot_download() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string()])
        .send()
        .await
        .unwrap();

    assert!(snapshot_dir.exists());
    assert!(snapshot_dir.to_string_lossy().contains("snapshots"));
    let config = snapshot_dir.join("config.json");
    assert!(config.exists());
}

// =============================================================================
// Conditional requests & ETag
// =============================================================================

#[tokio::test]
async fn test_cache_hit_no_redownload() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    repo.download_file().filename("config.json").send().await.unwrap();

    let blob = find_single_blob(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let mtime_before = std::fs::metadata(&blob).unwrap().modified().unwrap();

    // Second download should use 304 and not touch the blob
    repo.download_file().filename("config.json").send().await.unwrap();
    let mtime_after = std::fs::metadata(&blob).unwrap().modified().unwrap();
    assert_eq!(mtime_before, mtime_after);
}

#[tokio::test]
async fn test_force_download_bypasses_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    repo.download_file().filename("config.json").send().await.unwrap();

    let blob = find_single_blob(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let mtime_before = std::fs::metadata(&blob).unwrap().modified().unwrap();

    // Small delay so mtime can differ
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    repo.download_file()
        .filename("config.json")
        .force_download(true)
        .send()
        .await
        .unwrap();

    let mtime_after = std::fs::metadata(&blob).unwrap().modified().unwrap();
    assert!(mtime_after > mtime_before, "force_download should rewrite the blob");
}

#[tokio::test]
async fn test_force_download_ignores_no_exist() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // Create a stale .no_exist marker — network download should succeed
    // regardless since .no_exist is only consulted via resolve_from_cache_only
    let repo_folder = format!("models--{}", TEST_MODEL_CACHE_FRAGMENT);
    let fake_commit = "0000000000000000000000000000000000000000";
    let no_exist_dir = cache_dir.path().join(&repo_folder).join(".no_exist").join(fake_commit);
    std::fs::create_dir_all(&no_exist_dir).unwrap();
    std::fs::write(no_exist_dir.join("config.json"), b"").unwrap();
    let refs_dir = cache_dir.path().join(&repo_folder).join("refs");
    std::fs::create_dir_all(&refs_dir).unwrap();
    std::fs::write(refs_dir.join("main"), fake_commit).unwrap();

    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .force_download(true)
        .send()
        .await
        .unwrap();
    assert!(path.exists());
}

// =============================================================================
// .no_exist markers
// =============================================================================

#[tokio::test]
async fn test_no_exist_marker_on_404() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let result = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("this_file_does_not_exist_abc123.txt")
        .send()
        .await;
    assert!(matches!(result, Err(HFError::EntryNotFound { .. })));

    // .no_exist marker should have been written
    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let no_exist_dir = repo_folder.join(".no_exist");
    assert!(no_exist_dir.exists(), ".no_exist directory should exist");

    // Should have exactly one commit dir with the marker file
    let marker_found = walk_find(&no_exist_dir, "this_file_does_not_exist_abc123.txt");
    assert!(marker_found, ".no_exist marker file should exist");
}

#[tokio::test]
async fn test_no_exist_marker_prevents_request() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);

    // First download: 404 creates the .no_exist marker
    let _ = repo.download_file().filename("nonexistent_file_xyz789.txt").send().await;

    // .no_exist is checked via resolve_from_cache_only (local_files_only or
    // offline fallback), matching Python's try_to_load_from_cache behavior.
    let result = repo
        .download_file()
        .filename("nonexistent_file_xyz789.txt")
        .local_files_only(true)
        .send()
        .await;
    assert!(
        matches!(result, Err(HFError::EntryNotFound { .. })),
        "Should return EntryNotFound from .no_exist marker via local_files_only: {result:?}"
    );
}

#[tokio::test]
async fn test_no_exist_writes_ref_on_404() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let _ = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("no_such_file_ref_test.txt")
        .send()
        .await;

    // The refs/main file should have been written even though the file 404'd
    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let main_ref = repo_folder.join("refs").join("main");
    assert!(main_ref.exists(), "refs/main should be written on 404 with commit hash header");
    let commit = std::fs::read_to_string(&main_ref).unwrap();
    let commit = commit.trim();
    assert_eq!(commit.len(), 40, "ref should contain a 40-char commit hash, got: {commit}");
    assert!(commit.chars().all(|c| c.is_ascii_hexdigit()), "ref should be hex, got: {commit}");
}

// =============================================================================
// Ref file handling
// =============================================================================

#[tokio::test]
async fn test_ref_written_for_branch_download() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let main_ref = repo_folder.join("refs").join("main");
    assert!(main_ref.exists());
    let commit = std::fs::read_to_string(&main_ref).unwrap();
    let commit = commit.trim();
    assert_eq!(commit.len(), 40);
    assert!(commit.chars().all(|c| c.is_ascii_hexdigit()));
}

#[tokio::test]
async fn test_no_ref_for_commit_hash_download() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // First get the commit hash via a normal download
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let commit_hash = std::fs::read_to_string(repo_folder.join("refs").join("main"))
        .unwrap()
        .trim()
        .to_string();

    // Now download in a fresh cache using the commit hash directly
    let cache_dir2 = tempfile::tempdir().unwrap();
    let client2 = api_with_cache(cache_dir2.path());

    client2
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .revision(&commit_hash)
        .send()
        .await
        .unwrap();

    let repo_folder2 = find_repo_folder(cache_dir2.path(), TEST_MODEL_CACHE_FRAGMENT);
    let refs_dir = repo_folder2.join("refs");
    // refs dir should not exist (or be empty) when downloading by commit hash
    if refs_dir.exists() {
        let count = std::fs::read_dir(&refs_dir).unwrap().count();
        assert_eq!(count, 0, "No refs should be written for commit hash downloads");
    }
}

#[tokio::test]
async fn test_download_by_commit_hash() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // Get commit hash from a normal download
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();
    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let commit_hash = std::fs::read_to_string(repo_folder.join("refs").join("main"))
        .unwrap()
        .trim()
        .to_string();

    // Download by commit hash in fresh cache
    let cache_dir2 = tempfile::tempdir().unwrap();
    let client2 = api_with_cache(cache_dir2.path());
    let path = client2
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .revision(&commit_hash)
        .send()
        .await
        .unwrap();

    assert!(path.exists());
    let has_snapshot_segment = path
        .components()
        .collect::<Vec<_>>()
        .windows(2)
        .any(|w| w[0].as_os_str() == "snapshots" && w[1].as_os_str() == commit_hash.as_str());
    assert!(has_snapshot_segment, "Path should contain snapshots/<commit_hash>: {}", path.display());
}

// =============================================================================
// Transient error fallback
// =============================================================================

#[tokio::test]
async fn test_offline_fallback_with_cached_file() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // Populate cache
    let original_path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    // Create API with bogus endpoint (will fail to connect)
    let api_broken = HFClientBuilder::new()
        .cache_dir(cache_dir.path())
        .endpoint("http://localhost:1")
        .build()
        .unwrap();
    let result = api_broken
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await;
    assert!(result.is_ok(), "Should fall back to cached file, got: {result:?}");
    assert_eq!(result.unwrap(), original_path);
}

#[tokio::test]
async fn test_offline_fallback_without_cache_propagates_error() {
    let cache_dir = tempfile::tempdir().unwrap();
    let api_broken = HFClientBuilder::new()
        .cache_dir(cache_dir.path())
        .endpoint("http://localhost:1")
        .build()
        .unwrap();

    let result = api_broken
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await;
    assert!(result.is_err(), "Should propagate error when no cache available");
    // Should NOT be LocalEntryNotFound — should be the original connection error
    assert!(
        !matches!(result, Err(HFError::LocalEntryNotFound { .. })),
        "Error should be the original network error, not LocalEntryNotFound"
    );
}

// =============================================================================
// Snapshot download
// =============================================================================

#[tokio::test]
async fn test_snapshot_download_ignore_patterns() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .ignore_patterns(vec!["*.md".to_string()])
        .allow_patterns(vec!["*.json".to_string(), "*.md".to_string()])
        .send()
        .await
        .unwrap();

    // No .md files should be present
    let files = list_files_recursive(&snapshot_dir);
    assert!(files.iter().all(|f| !f.ends_with(".md")), "No .md files should exist: {files:?}");
    assert!(files.iter().any(|f| f.ends_with(".json")), "Should have .json files: {files:?}");
}

/// Verify the set-difference semantics when `allow_patterns` and `ignore_patterns` overlap:
/// the downloaded set must be `(matches any allow) AND (matches no ignore)`.
///
/// Concretely, we allow all `*.json`, then ignore `tokenizer*.json`. Files matching the
/// allow but also the ignore must not be downloaded; files matching only the allow must be.
#[tokio::test]
async fn test_snapshot_download_allow_and_ignore_set_difference() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // First, fetch the full file list so we can derive the expected set independently.
    let model = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let stream = model.list_tree().recursive(true).send().unwrap();
    futures::pin_mut!(stream);
    let mut repo_files: Vec<String> = Vec::new();
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::File { path, .. } = entry.unwrap() {
            repo_files.push(path);
        }
    }

    let allowed_jsons: Vec<&String> = repo_files.iter().filter(|f| f.ends_with(".json")).collect();
    let expected_present: Vec<&String> = allowed_jsons
        .iter()
        .copied()
        .filter(|f| {
            let name = f.rsplit('/').next().unwrap_or(f);
            !name.starts_with("tokenizer")
        })
        .collect();
    let expected_absent: Vec<&String> = allowed_jsons
        .iter()
        .copied()
        .filter(|f| {
            let name = f.rsplit('/').next().unwrap_or(f);
            name.starts_with("tokenizer")
        })
        .collect();

    // Skip if the repo doesn't contain enough variety to make the assertion meaningful.
    if expected_present.is_empty() || expected_absent.is_empty() {
        eprintln!(
            "skipping: {} doesn't have both an allowed-and-included and an allowed-and-ignored \
             json file (present={expected_present:?}, absent={expected_absent:?})",
            TEST_MODEL_REPO_ID,
        );
        return;
    }

    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string()])
        .ignore_patterns(vec!["tokenizer*.json".to_string()])
        .send()
        .await
        .unwrap();

    let files = list_files_recursive(&snapshot_dir);

    for f in &expected_present {
        assert!(files.iter().any(|got| got == *f), "expected {f} to be present, got {files:?}");
    }
    for f in &expected_absent {
        assert!(files.iter().all(|got| got != *f), "expected {f} to be absent (matches ignore), got {files:?}",);
    }
    // Nothing outside the allow set should be downloaded either.
    for got in &files {
        assert!(got.ends_with(".json"), "non-allow-matching file in snapshot: {got}");
    }
}

#[tokio::test]
async fn test_snapshot_download_local_files_only_miss() {
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let result = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .local_files_only(true)
        .send()
        .await;
    assert!(matches!(result, Err(HFError::LocalEntryNotFound { .. })));
}

#[tokio::test]
async fn test_snapshot_download_local_files_only_hit() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let dir1 = repo
        .snapshot_download()
        .allow_patterns(vec!["config.json".to_string()])
        .send()
        .await
        .unwrap();

    let dir2 = repo.snapshot_download().local_files_only(true).send().await.unwrap();
    assert_eq!(dir1, dir2);
}

#[tokio::test]
async fn test_snapshot_download_by_commit_hash() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    // First get the commit hash
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();
    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let commit_hash = std::fs::read_to_string(repo_folder.join("refs").join("main"))
        .unwrap()
        .trim()
        .to_string();

    // Snapshot download in fresh cache by commit hash
    let cache_dir2 = tempfile::tempdir().unwrap();
    let client2 = api_with_cache(cache_dir2.path());
    let snapshot_dir = client2
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .revision(&commit_hash)
        .allow_patterns(vec!["config.json".to_string()])
        .send()
        .await
        .unwrap();

    assert!(snapshot_dir.join("config.json").exists());
    assert!(snapshot_dir.to_string_lossy().contains(&commit_hash), "Snapshot dir should contain commit hash");

    // No ref should be written for commit hash revision
    let repo_folder2 = find_repo_folder(cache_dir2.path(), TEST_MODEL_CACHE_FRAGMENT);
    let refs_dir = repo_folder2.join("refs");
    if refs_dir.exists() {
        let count = std::fs::read_dir(&refs_dir).unwrap().count();
        assert_eq!(count, 0, "No refs should be written for commit hash snapshot");
    }
}

#[tokio::test]
async fn test_snapshot_download_force_download() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    repo.snapshot_download()
        .allow_patterns(vec!["config.json".to_string()])
        .send()
        .await
        .unwrap();

    let blob = find_single_blob(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let mtime_before = std::fs::metadata(&blob).unwrap().modified().unwrap();

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    repo.snapshot_download()
        .allow_patterns(vec!["config.json".to_string()])
        .force_download(true)
        .send()
        .await
        .unwrap();

    let mtime_after = std::fs::metadata(&blob).unwrap().modified().unwrap();
    assert!(mtime_after > mtime_before, "force_download should rewrite the blob");
}

#[tokio::test]
async fn test_snapshot_download_returns_correct_path() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["config.json".to_string()])
        .send()
        .await
        .unwrap();

    let path_str = snapshot_dir.to_string_lossy();
    let expected_fragment = format!("models--{}", TEST_MODEL_CACHE_FRAGMENT);
    assert!(path_str.contains(&expected_fragment), "Should contain {expected_fragment}: {path_str}");
    assert!(path_str.contains("snapshots"), "Should contain snapshots: {path_str}");
}

// =============================================================================
// Cache structure verification
// =============================================================================

#[tokio::test]
async fn test_cache_directory_layout() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    assert!(repo_folder.join("blobs").exists(), "blobs/ should exist");
    assert!(repo_folder.join("snapshots").exists(), "snapshots/ should exist");
    assert!(repo_folder.join("refs").exists(), "refs/ should exist");

    // Exactly one snapshot dir (a commit hash dir)
    let snap_entries: Vec<_> = std::fs::read_dir(repo_folder.join("snapshots"))
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert_eq!(snap_entries.len(), 1);
    let commit_dir_name = snap_entries[0].file_name().to_string_lossy().to_string();
    assert_eq!(commit_dir_name.len(), 40);
}

#[cfg(not(windows))]
#[tokio::test]
async fn test_blob_deduplication_across_downloads() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);

    // Download same file via single file download
    repo.download_file().filename("config.json").send().await.unwrap();

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let blob_count_before = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();

    // Download again via snapshot (should reuse the same blob)
    repo.snapshot_download()
        .allow_patterns(vec!["config.json".to_string()])
        .send()
        .await
        .unwrap();

    let blob_count_after = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();
    assert_eq!(blob_count_before, blob_count_after, "Blob should be reused, not duplicated");
}

/// When the same file is downloaded from two different revisions where its content is
/// unchanged, the cache should store one blob and write a separate snapshot directory
/// per revision, both linking to that single blob.
#[cfg(not(windows))]
#[tokio::test]
async fn test_blob_shared_across_revisions() {
    use futures::StreamExt;

    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);

    // Walk the commit history and find two commits where some candidate file has matching
    // etag — that's a file stable across an interval of history. We try a handful of typical
    // files and cap the number of commits inspected so the test stays fast.
    let commit_ids: Vec<String> = {
        let stream = repo.list_commits().send().unwrap();
        futures::pin_mut!(stream);
        let mut ids = Vec::new();
        while let Some(commit) = stream.next().await {
            ids.push(commit.unwrap().id);
            if ids.len() >= 12 {
                break;
            }
        }
        ids
    };

    let candidate_files = ["config.json", "README.md", "tokenizer_config.json", ".gitattributes"];
    let mut stable: Option<(String, String, String)> = None;
    'outer: for filename in &candidate_files {
        let mut by_etag: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
        for cid in &commit_ids {
            if let Ok(meta) = repo.get_file_metadata().filepath(*filename).revision(cid).send().await {
                by_etag.entry(meta.etag).or_default().push(cid.clone());
                if let Some(ids) = by_etag.values().find(|v| v.len() >= 2) {
                    stable = Some((filename.to_string(), ids[0].clone(), ids[1].clone()));
                    break 'outer;
                }
            }
        }
    }
    let Some((filename, rev_a, rev_b)) = stable else {
        eprintln!("skipping: no candidate file is stable across two recent commits in {TEST_MODEL_REPO_ID}");
        return;
    };
    assert_ne!(rev_a, rev_b);

    // Download the same file at each revision into the (currently empty) cache.
    let path_a = repo.download_file().filename(&filename).revision(&rev_a).send().await.unwrap();
    let path_b = repo.download_file().filename(&filename).revision(&rev_b).send().await.unwrap();

    // Each revision gets its own snapshot directory, but both must resolve to the same blob.
    assert_ne!(path_a, path_b, "expected distinct snapshot paths per revision");
    let blob_a = std::fs::canonicalize(&path_a).unwrap();
    let blob_b = std::fs::canonicalize(&path_b).unwrap();
    assert_eq!(blob_a, blob_b, "snapshots from {rev_a} and {rev_b} should resolve to the same blob");

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let blob_count = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();
    assert_eq!(blob_count, 1, "expected exactly one blob shared between revisions");

    let snapshot_dirs: Vec<_> = std::fs::read_dir(repo_folder.join("snapshots"))
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert_eq!(snapshot_dirs.len(), 2, "expected one snapshot dir per revision");
}

#[tokio::test]
async fn test_dataset_repo_type_cache_folder() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let path = client
        .dataset(TEST_DATASET_PARTS.0, TEST_DATASET_PARTS.1)
        .download_file()
        .filename("README.md")
        .send()
        .await
        .unwrap();
    assert!(path.exists());

    let repo_folder = find_repo_folder(cache_dir.path(), TEST_DATASET_CACHE_FRAGMENT);
    assert!(repo_folder.exists(), "Dataset cache folder not found");
}

#[tokio::test]
async fn test_download_to_local_dir_no_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let local_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .local_dir(local_dir.path().to_path_buf())
        .send()
        .await
        .unwrap();

    assert!(path.exists());
    assert!(path.starts_with(local_dir.path()), "File should be in local_dir");

    // Cache should be empty (no repo folders)
    let cache_entries: Vec<_> = std::fs::read_dir(cache_dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains("--"))
        .collect();
    assert!(cache_entries.is_empty(), "Cache should have no repo folders when using local_dir");
}

#[tokio::test]
async fn test_scan_and_delete_downloaded_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());
    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    for filename in ["config.json", "tokenizer_config.json"] {
        repo.download_file().filename(filename).send().await.unwrap();
    }

    let cache = client.scan_cache().send().await.unwrap();
    assert!(cache.warnings.is_empty(), "unexpected warnings: {:?}", cache.warnings);
    let [cached_repo] = cache.repos.as_slice() else {
        panic!("expected one cached repo, got {:?}", cache.repos);
    };
    assert_eq!(cached_repo.repo_id, TEST_MODEL_REPO_ID);
    let [revision] = cached_repo.revisions.as_slice() else {
        panic!("expected one cached revision, got {:?}", cached_repo.revisions);
    };
    assert_eq!(revision.files.len(), 2);
    let config = revision.files.iter().find(|file| file.file_name == "config.json").unwrap();

    let strategy = cache.delete_files([config]);
    assert_eq!(strategy.expected_freed_size, config.size_on_disk);
    strategy.execute().unwrap();
    assert!(!config.file_path.exists());
    assert!(!config.blob_path.exists());

    let cache = client.scan_cache().send().await.unwrap();
    let [cached_repo] = cache.repos.as_slice() else {
        panic!("expected one cached repo after file deletion, got {:?}", cache.repos);
    };
    let [revision] = cached_repo.revisions.as_slice() else {
        panic!("expected one cached revision after file deletion, got {:?}", cached_repo.revisions);
    };
    let remaining: Vec<&str> = revision.files.iter().map(|file| file.file_name.as_str()).collect();
    assert_eq!(remaining, ["tokenizer_config.json"]);
    assert_eq!(cache.size_on_disk, revision.files[0].size_on_disk);

    let repo_path = cached_repo.repo_path.clone();
    let strategy = cache.delete_revisions([revision.commit_hash.as_str()]);
    assert_eq!(strategy.repos, [repo_path.clone()].into());
    assert_eq!(strategy.expected_freed_size, cache.size_on_disk);
    strategy.execute().unwrap();
    assert!(!repo_path.exists());

    let cache = client.scan_cache().send().await.unwrap();
    assert!(cache.repos.is_empty(), "expected empty cache, got {:?}", cache.repos);
    assert_eq!(cache.size_on_disk, 0);
}

// =============================================================================
// Concurrent downloads
// =============================================================================

#[tokio::test]
async fn test_concurrent_downloads_same_file() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let mut handles = Vec::new();
    for _ in 0..4 {
        let client_clone = client.clone();
        let handle = tokio::spawn(async move {
            client_clone
                .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
                .download_file()
                .filename("config.json")
                .send()
                .await
        });
        handles.push(handle);
    }

    let mut paths = Vec::new();
    for handle in handles {
        let result = handle.await.unwrap();
        let path = result.unwrap();
        assert!(path.exists());
        paths.push(path);
    }

    // All should return the same path
    for p in &paths {
        assert_eq!(p, &paths[0]);
    }

    // Only one blob should exist
    let repo_folder = find_repo_folder(cache_dir.path(), TEST_MODEL_CACHE_FRAGMENT);
    let blob_count = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();
    assert_eq!(blob_count, 1, "Concurrent downloads should produce exactly 1 blob");
}

// =============================================================================
// Environment variable handling
// =============================================================================

#[test]
#[serial]
fn test_hf_hub_cache_env_var() {
    let dir = tempfile::tempdir().unwrap();
    // Save and set env
    let old_val = std::env::var(HF_HUB_CACHE).ok();
    // SAFETY: test runs serially (#[serial]) so no concurrent env access
    unsafe { std::env::set_var(HF_HUB_CACHE, dir.path()) };

    let client = HFClientBuilder::new().build().unwrap();
    // Verify through a download attempt that would use the cache dir
    // We can't easily inspect the private field, but we can check the
    // builder override works by using an explicit cache_dir
    let client2 = api_with_cache(dir.path());
    // Both should work without error
    drop(client);
    drop(client2);

    // Restore env
    match old_val {
        Some(v) => unsafe { std::env::set_var(HF_HUB_CACHE, v) },
        None => unsafe { std::env::remove_var(HF_HUB_CACHE) },
    }
}

#[test]
#[serial]
fn test_xdg_cache_home_env_var() {
    let dir = tempfile::tempdir().unwrap();
    // Save existing env vars
    let old_hub_cache = std::env::var(HF_HUB_CACHE).ok();
    let old_hf_home = std::env::var(HF_HOME).ok();
    let old_xdg = std::env::var(XDG_CACHE_HOME).ok();

    // SAFETY: test runs serially (#[serial]) so no concurrent env access
    unsafe {
        std::env::remove_var(HF_HUB_CACHE);
        std::env::remove_var(HF_HOME);
        std::env::set_var(XDG_CACHE_HOME, dir.path());
    }

    let client = HFClientBuilder::new().build().unwrap();
    drop(client);

    // Restore env
    // SAFETY: test runs serially (#[serial]) so no concurrent env access
    unsafe {
        match old_hub_cache {
            Some(v) => std::env::set_var(HF_HUB_CACHE, v),
            None => std::env::remove_var(HF_HUB_CACHE),
        }
        match old_hf_home {
            Some(v) => std::env::set_var(HF_HOME, v),
            None => std::env::remove_var(HF_HOME),
        }
        match old_xdg {
            Some(v) => std::env::set_var(XDG_CACHE_HOME, v),
            None => std::env::remove_var(XDG_CACHE_HOME),
        }
    }
}

// =============================================================================
// Cross-library interoperability tests (Python huggingface_hub)
// =============================================================================

fn python_available() -> bool {
    std::process::Command::new("python3").arg("--version").output().is_ok()
}

fn setup_python_venv() -> Option<&'static Path> {
    static VENV: OnceLock<Option<(tempfile::TempDir, PathBuf)>> = OnceLock::new();
    VENV.get_or_init(|| {
        if !python_available() {
            return None;
        }
        let dir = tempfile::tempdir().ok()?;
        let venv_dir = dir.path().join("venv");
        let status = std::process::Command::new("python3")
            .args(["-m", "venv", &venv_dir.to_string_lossy()])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }

        let pip = venv_dir.join("bin").join("pip");
        let status = std::process::Command::new(&pip)
            .args(["install", "--upgrade", "pip"])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }

        let status = std::process::Command::new(&pip)
            .args(["install", "-q", "huggingface_hub"])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }

        Some((dir, venv_dir))
    })
    .as_ref()
    .map(|(_, p)| p.as_path())
}

fn python_bin(venv_dir: &Path) -> PathBuf {
    venv_dir.join("bin").join("python")
}

#[tokio::test]
async fn test_interop_python_downloads_first() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "config.json")
print(path)
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python failed: {}", String::from_utf8_lossy(&output.stderr));

    let repo_folder = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains(TEST_MODEL_CACHE_FRAGMENT))
        .unwrap();
    let blob_count_before = std::fs::read_dir(repo_folder.path().join("blobs")).unwrap().count();

    let client = api_with_cache(&cache_dir);
    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();
    assert!(path.exists());

    let blob_count_after = std::fs::read_dir(repo_folder.path().join("blobs")).unwrap().count();
    assert_eq!(blob_count_before, blob_count_after);
}

#[tokio::test]
async fn test_interop_rust_downloads_first() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    let client = api_with_cache(&cache_dir);
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "config.json", local_files_only=True)
print(path)
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(
        output.status.success(),
        "Python local_files_only failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn test_interop_mixed_partial_downloads() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
hf_hub_download("{repo_id}", "README.md")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success());

    let client = api_with_cache(&cache_dir);
    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    repo.download_file().filename("config.json").send().await.unwrap();

    let readme_path = repo
        .download_file()
        .filename("README.md")
        .local_files_only(true)
        .send()
        .await
        .unwrap();
    assert!(readme_path.exists());

    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "config.json", local_files_only=True)
print(path)
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(
        output.status.success(),
        "Python can't find Rust's file: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn test_interop_python_snapshot_rust_snapshot() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import snapshot_download
path = snapshot_download("{repo_id}", allow_patterns=["*.json"])
print(path)
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(
        output.status.success(),
        "Python snapshot_download failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let repo_folder = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains(TEST_MODEL_CACHE_FRAGMENT))
        .unwrap();
    let blob_count_before = std::fs::read_dir(repo_folder.path().join("blobs")).unwrap().count();

    let client = api_with_cache(&cache_dir);
    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string()])
        .send()
        .await
        .unwrap();
    assert!(snapshot_dir.exists());

    let blob_count_after = std::fs::read_dir(repo_folder.path().join("blobs")).unwrap().count();
    assert_eq!(blob_count_before, blob_count_after);
}

#[tokio::test]
async fn test_interop_rust_writes_python_validates_cache() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Rust snapshot_download: multiple files into cache
    let client = api_with_cache(&cache_dir);
    let snapshot_dir = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string(), "*.md".to_string()])
        .send()
        .await
        .unwrap();
    assert!(snapshot_dir.exists());

    // Collect filenames Rust cached
    let mut rust_files: Vec<String> = Vec::new();
    let mut stack = vec![snapshot_dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let rel = path.strip_prefix(&snapshot_dir).unwrap();
                rust_files.push(rel.to_string_lossy().to_string());
            }
        }
    }
    assert!(rust_files.len() >= 2, "Expected at least 2 cached files, got: {rust_files:?}");

    // Python validates the cache structure and reads every file
    let rust_files_json = serde_json::to_string(&rust_files).unwrap();
    let script = format!(
        r#"
import json
import os
import sys

os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"

from huggingface_hub import hf_hub_download, scan_cache_dir

# 1. scan_cache_dir must find the repo with correct structure
cache_info = scan_cache_dir("{cache}")
repos = [r for r in cache_info.repos if "{repo_id}" in r.repo_id]
assert len(repos) == 1, f"Expected 1 gpt2 repo, found {{len(repos)}}"
repo = repos[0]
assert len(repo.revisions) >= 1, f"Expected >=1 revision, found {{len(repo.revisions)}}"

revision = next(iter(repo.revisions))
snapshot_path = str(revision.snapshot_path)
cached_rel_paths = set()
for f in revision.files:
    rel = os.path.relpath(str(f.file_path), snapshot_path)
    cached_rel_paths.add(rel)
rust_files = set(json.loads('{rust_files_json}'))
assert rust_files.issubset(cached_rel_paths), (
    f"Rust files {{rust_files}} not all found in Python scan: {{cached_rel_paths}}"
)

# 2. Every file must be readable via hf_hub_download with local_files_only=True
for filename in rust_files:
    path = hf_hub_download("{repo_id}", filename, local_files_only=True)
    size = os.path.getsize(path)
    assert size > 0, f"File {{filename}} is empty at {{path}}"

# 3. Verify config.json content is valid JSON with expected field
config_path = hf_hub_download("{repo_id}", "config.json", local_files_only=True)
with open(config_path) as f:
    config = json.load(f)
assert "model_type" in config, f"config.json missing model_type: {{list(config.keys())}}"

print("ALL_CHECKS_PASSED")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
        rust_files_json = rust_files_json,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python validation failed.\nstdout: {stdout}\nstderr: {stderr}");
    assert!(
        stdout.contains("ALL_CHECKS_PASSED"),
        "Python did not complete all checks.\nstdout: {stdout}\nstderr: {stderr}"
    );
}

// =============================================================================
// Xet cache tests
// =============================================================================

#[tokio::test]
async fn test_xet_download_to_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let path = match client
        .model("hf-internal-testing", "tiny-gemma3")
        .download_file()
        .filename("model.safetensors")
        .send()
        .await
    {
        Ok(p) => p,
        Err(e) => {
            let err_str = e.to_string();
            if err_str.contains("not found") || err_str.contains("Not Found") {
                eprintln!("Skipping xet cache test: repo not found");
                return;
            }
            panic!("Unexpected error: {err_str}");
        },
    };

    assert!(path.exists());
    assert!(path.to_string_lossy().contains("snapshots"));

    let file_size = std::fs::metadata(&path).unwrap().len();
    assert!(file_size > 1_000_000, "Expected large file, got {file_size} bytes");

    // Blob should exist (LFS files use SHA-256 etag = 64 hex chars)
    let repo_folder = std::fs::read_dir(cache_dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains("tiny-gemma3"))
        .expect("repo folder not found");
    let blobs_dir = repo_folder.path().join("blobs");
    assert!(blobs_dir.exists());
    let blobs: Vec<_> = std::fs::read_dir(&blobs_dir).unwrap().filter_map(|e| e.ok()).collect();
    assert!(!blobs.is_empty());

    // Symlink should point to blob
    #[cfg(not(windows))]
    {
        let meta = std::fs::symlink_metadata(&path).unwrap();
        assert!(meta.file_type().is_symlink());
        let target = std::fs::read_link(&path).unwrap();
        assert!(target.to_string_lossy().contains("blobs"));
    }

    // Ref should exist
    let refs_dir = repo_folder.path().join("refs");
    assert!(refs_dir.exists());
    let main_ref = refs_dir.join("main");
    assert!(main_ref.exists());

    // Second download should be a cache hit (same path returned)
    let path2 = client
        .model("hf-internal-testing", "tiny-gemma3")
        .download_file()
        .filename("model.safetensors")
        .send()
        .await
        .unwrap();
    assert_eq!(path, path2);

    // local_files_only should work
    let path3 = client
        .model("hf-internal-testing", "tiny-gemma3")
        .download_file()
        .filename("model.safetensors")
        .local_files_only(true)
        .send()
        .await
        .unwrap();
    assert_eq!(path, path3);
}

#[tokio::test]
async fn test_xet_snapshot_download_to_cache() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let snapshot_dir = match client
        .model("hf-internal-testing", "tiny-gemma3")
        .snapshot_download()
        .send()
        .await
    {
        Ok(d) => d,
        Err(e) => {
            let err_str = e.to_string();
            if err_str.contains("not found") || err_str.contains("Not Found") {
                eprintln!("Skipping xet snapshot test: repo not found");
                return;
            }
            panic!("Unexpected error: {err_str}");
        },
    };

    assert!(snapshot_dir.exists());
    assert!(snapshot_dir.to_string_lossy().contains("snapshots"));

    let repo_folder = find_repo_folder(cache_dir.path(), "tiny-gemma3");
    assert!(repo_folder.join("blobs").exists());
    assert!(repo_folder.join("refs").join("main").exists());

    let files = list_files_recursive(&snapshot_dir);
    assert!(!files.is_empty(), "Snapshot should contain files");
}

#[tokio::test]
async fn test_xet_cache_hit_second_download() {
    let Some(_) = api() else { return };
    let cache_dir = tempfile::tempdir().unwrap();
    let client = api_with_cache(cache_dir.path());

    let repo = client.model("hf-internal-testing", "tiny-gemma3");

    let path1 = match repo.download_file().filename("model.safetensors").send().await {
        Ok(p) => p,
        Err(e) => {
            let err_str = e.to_string();
            if err_str.contains("not found") || err_str.contains("Not Found") {
                eprintln!("Skipping xet cache hit test: repo not found");
                return;
            }
            panic!("Unexpected error: {err_str}");
        },
    };

    let blob = find_single_blob(cache_dir.path(), "tiny-gemma3");
    let mtime_before = std::fs::metadata(&blob).unwrap().modified().unwrap();

    // Second download: should be a cache hit (blob not rewritten)
    let path2 = repo.download_file().filename("model.safetensors").send().await.unwrap();
    assert_eq!(path1, path2);

    let mtime_after = std::fs::metadata(&blob).unwrap().modified().unwrap();
    assert_eq!(mtime_before, mtime_after, "Blob should not be rewritten on cache hit");
}

// =============================================================================
// New interop tests: .no_exist and ref interop
// =============================================================================

#[tokio::test]
async fn test_interop_rust_no_exist_python_reads() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Rust: trigger a 404 to create a .no_exist marker
    let client = api_with_cache(&cache_dir);
    let _ = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("interop_no_exist_test_file.txt")
        .send()
        .await;

    // Python: try_to_load_from_cache should recognize the .no_exist marker
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub.file_download import try_to_load_from_cache
result = try_to_load_from_cache("{repo_id}", "interop_no_exist_test_file.txt")
# result should be _CACHED_NO_EXIST (a special sentinel) or None
# _CACHED_NO_EXIST is not None and not a string path
if result is None:
    print("NOT_FOUND_IN_CACHE")
elif isinstance(result, str):
    print(f"FOUND_FILE:{{result}}")
else:
    print("CACHED_NO_EXIST")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python failed.\nstdout: {stdout}\nstderr: {stderr}");
    assert_eq!(
        stdout, "CACHED_NO_EXIST",
        "Python should recognize Rust's .no_exist marker.\nstdout: {stdout}\nstderr: {stderr}"
    );
}

#[tokio::test]
async fn test_interop_rust_ref_python_reads() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Rust: download to create refs/main
    let client = api_with_cache(&cache_dir);
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    // Python: hf_hub_download with local_files_only should find it via the ref
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "config.json", local_files_only=True)
assert os.path.exists(path), f"File not found: {{path}}"
print("REF_INTEROP_OK")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python ref interop failed.\nstdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("REF_INTEROP_OK"));
}

#[tokio::test]
async fn test_interop_python_no_exist_rust_reads() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Python: trigger 404 to create .no_exist marker
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
try:
    hf_hub_download("{repo_id}", "python_no_exist_interop_test.txt")
except Exception:
    pass
print("DONE")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python failed: {}", String::from_utf8_lossy(&output.stderr));

    // Rust: local_files_only should find the .no_exist marker via resolve_from_cache_only
    let client = api_with_cache(&cache_dir);
    let result = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("python_no_exist_interop_test.txt")
        .local_files_only(true)
        .send()
        .await;
    assert!(
        matches!(result, Err(HFError::EntryNotFound { .. })),
        "Rust should recognize Python's .no_exist marker via local_files_only: {result:?}"
    );
}

#[tokio::test]
async fn test_interop_python_ref_rust_local_files_only() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Python downloads file (creates refs/main + blob + symlink)
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
hf_hub_download("{repo_id}", "config.json")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python failed: {}", String::from_utf8_lossy(&output.stderr));

    // Rust: local_files_only should find the file via Python's ref
    let client = api_with_cache(&cache_dir);
    let path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .local_files_only(true)
        .send()
        .await
        .unwrap();
    assert!(path.exists());
    let content: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(content.get("model_type").is_some());
}

#[tokio::test]
async fn test_interop_rust_snapshot_python_snapshot_reuse() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Rust snapshot_download first
    let client = api_with_cache(&cache_dir);
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string()])
        .send()
        .await
        .unwrap();

    let repo_folder = find_repo_folder(&cache_dir, TEST_MODEL_CACHE_FRAGMENT);
    let blob_count_before = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();

    // Python snapshot_download same patterns — should reuse Rust's blobs
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import snapshot_download
snapshot_download("{repo_id}", allow_patterns=["*.json"])
print("OK")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python snapshot failed: {}", String::from_utf8_lossy(&output.stderr));

    let blob_count_after = std::fs::read_dir(repo_folder.join("blobs")).unwrap().count();
    assert_eq!(blob_count_before, blob_count_after, "Python should reuse Rust's blobs");
}

#[tokio::test]
async fn test_interop_dataset_repo_type() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Rust downloads a dataset file
    let client = api_with_cache(&cache_dir);
    client
        .dataset(TEST_DATASET_PARTS.0, TEST_DATASET_PARTS.1)
        .download_file()
        .filename("README.md")
        .send()
        .await
        .unwrap();

    // Python reads the same file with local_files_only
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{dataset_repo_id}", "README.md", repo_type="dataset", local_files_only=True)
assert os.path.exists(path), f"Not found: {{path}}"
assert os.path.getsize(path) > 0
print("DATASET_INTEROP_OK")
"#,
        cache = cache_dir.display(),
        token = token,
        dataset_repo_id = TEST_DATASET_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python dataset interop failed.\nstdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("DATASET_INTEROP_OK"));
}

#[cfg(not(windows))]
#[tokio::test]
async fn test_interop_symlink_target_format() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Python downloads file — creates the canonical symlink format
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "config.json")
link = os.readlink(path)
print(link)
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python failed: {}", String::from_utf8_lossy(&output.stderr));
    let python_link_target = String::from_utf8_lossy(&output.stdout).trim().to_string();

    // Rust downloads same file into a fresh cache
    let cache_dir2 = base_dir.path().join("cache2");
    std::fs::create_dir_all(&cache_dir2).unwrap();
    let client = api_with_cache(&cache_dir2);
    let rust_path = client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();
    let rust_link_target = std::fs::read_link(&rust_path).unwrap().to_string_lossy().to_string();

    // Both should use the same relative symlink format (e.g., "../../blobs/<etag>")
    assert_eq!(python_link_target, rust_link_target, "Symlink target format should match between Python and Rust");
}

#[tokio::test]
async fn test_interop_conditional_request_reuse() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Python downloads file — creates blob + symlink + ref
    let script = format!(
        r#"
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import hf_hub_download
hf_hub_download("{repo_id}", "config.json")
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    assert!(output.status.success(), "Python failed: {}", String::from_utf8_lossy(&output.stderr));

    // Record blob mtime after Python's download
    let repo_folder = find_repo_folder(&cache_dir, TEST_MODEL_CACHE_FRAGMENT);
    let blobs_dir = repo_folder.join("blobs");
    let blob = std::fs::read_dir(&blobs_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .next()
        .unwrap()
        .path();
    let mtime_before = std::fs::metadata(&blob).unwrap().modified().unwrap();

    // Rust downloads same file — should read etag from Python's symlink,
    // send If-None-Match, get 304, and NOT rewrite the blob
    let client = api_with_cache(&cache_dir);
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .download_file()
        .filename("config.json")
        .send()
        .await
        .unwrap();

    let mtime_after = std::fs::metadata(&blob).unwrap().modified().unwrap();
    assert_eq!(mtime_before, mtime_after, "Rust should use conditional request (304) and not rewrite Python's blob");
}

#[tokio::test]
async fn test_interop_scan_cache_counts_match() {
    let Some(_) = api() else { return };
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let Some(venv_dir) = setup_python_venv() else {
        return;
    };
    let python = python_bin(venv_dir);
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");

    // Download multiple files via both libraries to populate the cache
    let client = api_with_cache(&cache_dir);
    client
        .model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1)
        .snapshot_download()
        .allow_patterns(vec!["*.json".to_string(), "*.md".to_string()])
        .send()
        .await
        .unwrap();

    // Python: scan_cache_dir and report metrics
    let script = format!(
        r#"
import json
import os
os.environ["HF_HUB_CACHE"] = "{cache}"
os.environ["HF_TOKEN"] = "{token}"
from huggingface_hub import scan_cache_dir
info = scan_cache_dir("{cache}")
repos = [r for r in info.repos if "{repo_id}" in r.repo_id]
assert len(repos) == 1
repo = repos[0]
print(json.dumps({{
    "nb_files": repo.nb_files,
    "size_on_disk": repo.size_on_disk,
    "num_revisions": len(repo.revisions),
    "repo_id": repo.repo_id,
}}))
"#,
        cache = cache_dir.display(),
        token = token,
        repo_id = TEST_MODEL_REPO_ID,
    );
    let output = std::process::Command::new(&python).args(["-c", &script]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python scan failed.\nstdout: {stdout}\nstderr: {stderr}");

    let python_metrics: serde_json::Value = serde_json::from_str(&stdout).unwrap();

    // Count unique blobs and total size from Rust's perspective
    let repo_folder = find_repo_folder(&cache_dir, TEST_MODEL_CACHE_FRAGMENT);
    let blobs_dir = repo_folder.join("blobs");
    let mut rust_nb_files = 0usize;
    let mut rust_size: u64 = 0;
    for entry in std::fs::read_dir(&blobs_dir).unwrap().filter_map(|e| e.ok()) {
        rust_nb_files += 1;
        rust_size += std::fs::metadata(entry.path()).unwrap().len();
    }

    assert_eq!(
        rust_nb_files,
        python_metrics["nb_files"].as_u64().unwrap() as usize,
        "nb_files should match between Rust blob count and Python scan_cache_dir"
    );
    assert_eq!(
        rust_size,
        python_metrics["size_on_disk"].as_u64().unwrap(),
        "size_on_disk should match between Rust and Python"
    );
}

// =============================================================================
// Interop: cache scan and delete (Python scan_cache_dir / DeleteCacheStrategy)
// =============================================================================

/// Files deduplicated by Python's shared-blob store: both repos hold the same xet payload.
const SHARED_XET_REPOS: [(&str, &str); 2] = [
    ("hf-internal-testing", "tiny-random-LlamaForCausalLM"),
    ("hf-internal-testing", "llama-tokenizer"),
];
const SHARED_XET_FILE: &str = "tokenizer.model";
const UNKNOWN_REVISION: &str = "0000000000000000000000000000000000000000";

/// Runs one command against `huggingface_hub`'s cache manager and prints its JSON result.
/// Scans and strategies are normalized to the same shape as [`rust_scan_json`] and
/// [`rust_strategy_json`].
const PY_CACHE_DRIVER: &str = r#"
import json
import os
import sys

from huggingface_hub import hf_hub_download, scan_cache_dir

CACHE = os.environ["HF_HUB_CACHE"]


def scan_json(info):
    return {
        "size_on_disk": info.size_on_disk,
        "warnings": len(info.warnings),
        "incomplete_files": sorted([str(f.file_path), f.size_on_disk] for f in info.incomplete_files),
        "repos": sorted(
            (
                {
                    "repo_id": repo.repo_id,
                    "repo_type": repo.repo_type,
                    "repo_path": str(repo.repo_path),
                    "size_on_disk": repo.size_on_disk,
                    "nb_files": repo.nb_files,
                    "revisions": sorted(
                        (
                            {
                                "commit_hash": rev.commit_hash,
                                "refs": sorted(rev.refs),
                                "snapshot_path": str(rev.snapshot_path),
                                "size_on_disk": rev.size_on_disk,
                                "files": sorted(
                                    (
                                        {
                                            "file_name": f.file_name,
                                            "file_path": str(f.file_path),
                                            "blob_path": str(f.blob_path),
                                            "size_on_disk": f.size_on_disk,
                                        }
                                        for f in rev.files
                                    ),
                                    key=lambda f: f["file_path"],
                                ),
                            }
                            for rev in repo.revisions
                        ),
                        key=lambda rev: rev["commit_hash"],
                    ),
                }
                for repo in info.repos
            ),
            key=lambda repo: repo["repo_path"],
        ),
    }


def strategy_json(strategy):
    out = {"expected_freed_size": strategy.expected_freed_size}
    for field in ("blobs", "refs", "repos", "snapshots", "files"):
        out[field] = sorted(str(p) for p in getattr(strategy, field))
    return out


def plan(info, selection):
    if selection["kind"] == "revisions":
        return info.delete_revisions(*selection["revisions"])
    by_path = {str(f.file_path): f for repo in info.repos for rev in repo.revisions for f in rev.files}
    return info.delete_files(*(by_path[p] for p in selection["files"]))


command, arg = sys.argv[1], json.loads(sys.argv[2])
if command == "scan":
    result = scan_json(scan_cache_dir(CACHE))
elif command == "strategy":
    result = strategy_json(plan(scan_cache_dir(CACHE), arg))
elif command == "delete":
    plan(scan_cache_dir(CACHE), arg).execute()
    result = None
elif command == "download":
    result = [
        hf_hub_download(
            d["repo_id"],
            d["filename"],
            repo_type=d.get("repo_type"),
            revision=d.get("revision"),
            local_files_only=d.get("local_files_only", False),
        )
        for d in arg
    ]
else:
    raise SystemExit(f"unknown command {command}")
print(json.dumps(result))
"#;

fn run_py_cache_driver(python: &Path, cache_dir: &Path, command: &str, arg: &Value) -> Value {
    let token = resolve_prod_token().expect("HF_TOKEN or HF_PROD_TOKEN required");
    let output = std::process::Command::new(python)
        .args(["-c", PY_CACHE_DRIVER, command, &arg.to_string()])
        .env(HF_HUB_CACHE, cache_dir)
        .env(HF_TOKEN, token)
        .env(HF_ENDPOINT, PROD_ENDPOINT)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Python `{command}` failed.\nstdout: {stdout}\nstderr: {stderr}");
    let last_line = stdout.lines().last().unwrap_or_default();
    serde_json::from_str(last_line).unwrap_or_else(|e| panic!("bad JSON from Python `{command}` ({e}): {stdout}"))
}

fn python_download(python: &Path, cache_dir: &Path, downloads: Value) -> Vec<PathBuf> {
    let paths = run_py_cache_driver(python, cache_dir, "download", &downloads);
    paths
        .as_array()
        .unwrap()
        .iter()
        .map(|p| PathBuf::from(p.as_str().unwrap()))
        .collect()
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn sorted_by_key(mut values: Vec<Value>, key: &str) -> Vec<Value> {
    values.sort_by(|a, b| a[key].as_str().cmp(&b[key].as_str()));
    values
}

fn rust_scan_json(cache: &HFCacheInfo) -> Value {
    let repos = cache
        .repos
        .iter()
        .map(|repo| {
            let revisions = repo
                .revisions
                .iter()
                .map(|revision| {
                    let files = revision
                        .files
                        .iter()
                        .map(|file| {
                            json!({
                                "file_name": file.file_name,
                                "file_path": path_string(&file.file_path),
                                "blob_path": path_string(&file.blob_path),
                                "size_on_disk": file.size_on_disk,
                            })
                        })
                        .collect();
                    let mut refs = revision.refs.clone();
                    refs.sort();
                    json!({
                        "commit_hash": revision.commit_hash,
                        "refs": refs,
                        "snapshot_path": path_string(&revision.snapshot_path),
                        "size_on_disk": revision.size_on_disk,
                        "files": sorted_by_key(files, "file_path"),
                    })
                })
                .collect();
            json!({
                "repo_id": repo.repo_id,
                "repo_type": repo.repo_type,
                "repo_path": path_string(&repo.repo_path),
                "size_on_disk": repo.size_on_disk,
                "nb_files": repo.nb_files,
                "revisions": sorted_by_key(revisions, "commit_hash"),
            })
        })
        .collect();
    let mut incomplete_files: Vec<(String, u64)> = cache
        .incomplete_files
        .iter()
        .map(|file| (path_string(&file.file_path), file.size_on_disk))
        .collect();
    incomplete_files.sort();
    json!({
        "size_on_disk": cache.size_on_disk,
        "warnings": cache.warnings.len(),
        "incomplete_files": incomplete_files,
        "repos": sorted_by_key(repos, "repo_path"),
    })
}

fn rust_strategy_json(strategy: &DeleteCacheStrategy) -> Value {
    let paths = |set: &std::collections::BTreeSet<PathBuf>| {
        let mut paths: Vec<String> = set.iter().map(|p| path_string(p)).collect();
        paths.sort();
        paths
    };
    json!({
        "expected_freed_size": strategy.expected_freed_size,
        "blobs": paths(&strategy.blobs),
        "refs": paths(&strategy.refs),
        "repos": paths(&strategy.repos),
        "snapshots": paths(&strategy.snapshots),
        "files": paths(&strategy.files),
    })
}

fn rust_plan(cache: &HFCacheInfo, selection: &Value) -> DeleteCacheStrategy {
    let strings = |key: &str| -> Vec<String> {
        selection[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect()
    };
    match selection["kind"].as_str().unwrap() {
        "revisions" => cache.delete_revisions(strings("revisions")),
        "files" => {
            let wanted = strings("files");
            let files = cache
                .repos
                .iter()
                .flat_map(|repo| &repo.revisions)
                .flat_map(|revision| &revision.files)
                .filter(|file| wanted.contains(&path_string(&file.file_path)));
            cache.delete_files(files)
        },
        kind => panic!("unknown selection kind {kind}"),
    }
}

fn revisions_selection(revisions: &[&str]) -> Value {
    json!({ "kind": "revisions", "revisions": revisions })
}

fn files_selection(files: &[&Path]) -> Value {
    let files: Vec<String> = files.iter().map(|p| path_string(p)).collect();
    json!({ "kind": "files", "files": files })
}

fn cached_repo<'a>(cache: &'a HFCacheInfo, repo_id: &str) -> &'a CachedRepoInfo {
    cache
        .repos
        .iter()
        .find(|repo| repo.repo_id == repo_id)
        .unwrap_or_else(|| panic!("{repo_id} not in cache"))
}

fn cached_file<'a>(cache: &'a HFCacheInfo, repo_id: &str, file_name: &str) -> &'a CachedFileInfo {
    cached_repo(cache, repo_id)
        .revisions
        .iter()
        .flat_map(|revision| &revision.files)
        .find(|file| file.file_name == file_name)
        .unwrap_or_else(|| panic!("{file_name} of {repo_id} not in cache"))
}

fn revision_hashes(cache: &HFCacheInfo, repo_id: &str) -> Vec<String> {
    cached_repo(cache, repo_id)
        .revisions
        .iter()
        .map(|revision| revision.commit_hash.clone())
        .collect()
}

/// Scans with both libraries and asserts they report the same cache.
async fn assert_scans_match(client: &HFClient, python: &Path, cache_dir: &Path) -> HFCacheInfo {
    let cache = client.scan_cache().send().await.unwrap();
    let rust = rust_scan_json(&cache);
    let python = run_py_cache_driver(python, cache_dir, "scan", &Value::Null);
    assert_eq!(
        rust,
        python,
        "Rust and Python scans differ.\nrust: {}\npython: {}",
        serde_json::to_string_pretty(&rust).unwrap(),
        serde_json::to_string_pretty(&python).unwrap()
    );
    cache
}

/// Asserts both libraries plan the same deletion for `selection`, and returns Rust's plan.
fn assert_strategies_match(
    cache: &HFCacheInfo,
    python: &Path,
    cache_dir: &Path,
    selection: &Value,
) -> DeleteCacheStrategy {
    let strategy = rust_plan(cache, selection);
    let rust = rust_strategy_json(&strategy);
    let python = run_py_cache_driver(python, cache_dir, "strategy", selection);
    assert_eq!(rust, python, "delete strategies differ for {selection}");
    strategy
}

fn shared_xet_repo_id(index: usize) -> String {
    let (owner, name) = SHARED_XET_REPOS[index];
    format!("{owner}/{name}")
}

/// The store payload a shared-blob symlink resolves to, asserting it lives in Python's store.
fn shared_store_payload(cache_dir: &Path, blob_path: &Path) -> PathBuf {
    assert!(
        std::fs::symlink_metadata(blob_path).unwrap().file_type().is_symlink(),
        "{} should link into the shared-blob store",
        blob_path.display()
    );
    let payload = std::fs::canonicalize(blob_path).unwrap();
    let store = std::fs::canonicalize(cache_dir).unwrap().join("blobs");
    assert!(payload.starts_with(&store), "{} is outside {}", payload.display(), store.display());
    payload
}

fn manifest_path(payload: &Path) -> PathBuf {
    let mut name = payload.file_name().unwrap().to_os_string();
    name.push(".refs");
    payload.with_file_name(name)
}

/// The second-newest commit of the test model, for a revision without a ref.
async fn older_test_model_commit(client: &HFClient) -> String {
    let repo = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let stream = repo.list_commits().limit(2).send().unwrap();
    futures::pin_mut!(stream);
    let mut ids = Vec::new();
    while let Some(commit) = stream.next().await {
        ids.push(commit.unwrap().id);
    }
    assert_eq!(ids.len(), 2, "{TEST_MODEL_REPO_ID} needs two commits");
    ids.pop().unwrap()
}

/// Fills `cache_dir` with both libraries: Rust writes regular blobs (two revisions of the test
/// model, the test dataset, the first shared-xet repo), Python writes the second shared-xet
/// repo through its shared-blob store, and an orphaned `.incomplete` download is left behind.
async fn populate_mixed_cache(client: &HFClient, python: &Path, cache_dir: &Path) -> String {
    let model = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);
    let older = older_test_model_commit(client).await;
    model.download_file().filename("config.json").send().await.unwrap();
    model.download_file().filename(".gitattributes").send().await.unwrap();
    model
        .download_file()
        .filename(".gitattributes")
        .revision(&older)
        .send()
        .await
        .unwrap();
    client
        .dataset(TEST_DATASET_PARTS.0, TEST_DATASET_PARTS.1)
        .download_file()
        .filename("README.md")
        .send()
        .await
        .unwrap();
    let (owner, name) = SHARED_XET_REPOS[0];
    client
        .model(owner, name)
        .download_file()
        .filename(SHARED_XET_FILE)
        .send()
        .await
        .unwrap();

    python_download(python, cache_dir, json!([{ "repo_id": shared_xet_repo_id(1), "filename": SHARED_XET_FILE }]));

    let model_folder = find_repo_folder(cache_dir, TEST_MODEL_CACHE_FRAGMENT);
    std::fs::write(model_folder.join("blobs").join("deadbeef.incomplete"), b"partial").unwrap();
    older
}

#[tokio::test]
async fn test_interop_scan_matches_python() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);

    populate_mixed_cache(&client, &python, &cache_dir).await;

    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    assert_eq!(cache.repos.len(), 4);
    assert_eq!(cache.incomplete_files.len(), 1);
    assert_eq!(revision_hashes(&cache, TEST_MODEL_REPO_ID).len(), 2);
    let shared = cached_file(&cache, &shared_xet_repo_id(1), SHARED_XET_FILE);
    shared_store_payload(&cache_dir, &shared.blob_path);
}

#[tokio::test]
async fn test_interop_delete_strategies_match_python() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);

    let older = populate_mixed_cache(&client, &python, &cache_dir).await;
    let cache = client.scan_cache().send().await.unwrap();

    let model_revisions = revision_hashes(&cache, TEST_MODEL_REPO_ID);
    let main_revision = model_revisions.iter().find(|hash| **hash != older).unwrap();
    let shared_revisions = revision_hashes(&cache, &shared_xet_repo_id(1));
    let dataset_revisions = revision_hashes(&cache, TEST_DATASET_REPO_ID);
    let selections = [
        revisions_selection(&[&older]),
        revisions_selection(&[main_revision, UNKNOWN_REVISION]),
        revisions_selection(&[&model_revisions[0], &model_revisions[1]]),
        revisions_selection(&[&shared_revisions[0], &dataset_revisions[0]]),
        files_selection(&[&cached_file(&cache, TEST_MODEL_REPO_ID, "config.json").file_path]),
        files_selection(&[&cached_file(&cache, &shared_xet_repo_id(1), SHARED_XET_FILE).file_path]),
        files_selection(&[
            &cached_file(&cache, &shared_xet_repo_id(0), SHARED_XET_FILE).file_path,
            &cached_file(&cache, TEST_DATASET_REPO_ID, "README.md").file_path,
        ]),
    ];
    for selection in &selections {
        assert_strategies_match(&cache, &python, &cache_dir, selection);
    }
}

#[tokio::test]
async fn test_interop_rust_deletes_python_shared_blobs() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);
    let [kept_repo, deleted_repo] = [shared_xet_repo_id(0), shared_xet_repo_id(1)];

    python_download(
        &python,
        &cache_dir,
        json!([
            { "repo_id": kept_repo, "filename": SHARED_XET_FILE },
            { "repo_id": deleted_repo, "filename": SHARED_XET_FILE },
        ]),
    );
    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    let payload = shared_store_payload(&cache_dir, &cached_file(&cache, &kept_repo, SHARED_XET_FILE).blob_path);
    assert_eq!(
        shared_store_payload(&cache_dir, &cached_file(&cache, &deleted_repo, SHARED_XET_FILE).blob_path),
        payload,
        "both repos should share one store payload"
    );
    let manifest = manifest_path(&payload);
    assert!(manifest.is_file(), "missing manifest {}", manifest.display());

    let revisions = revision_hashes(&cache, &deleted_repo);
    let revisions: Vec<&str> = revisions.iter().map(String::as_str).collect();
    let strategy = assert_strategies_match(&cache, &python, &cache_dir, &revisions_selection(&revisions));
    strategy.execute().unwrap();
    assert!(!cached_repo(&cache, &deleted_repo).repo_path.exists());
    assert!(payload.is_file(), "payload still linked from {kept_repo} must survive");

    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    assert_eq!(cache.repos.len(), 1);
    let [kept_path] = python_download(
        &python,
        &cache_dir,
        json!([{ "repo_id": kept_repo, "filename": SHARED_XET_FILE, "local_files_only": true }]),
    )
    .try_into()
    .unwrap();
    assert_eq!(std::fs::canonicalize(kept_path).unwrap(), payload);

    let revisions = revision_hashes(&cache, &kept_repo);
    let revisions: Vec<&str> = revisions.iter().map(String::as_str).collect();
    let strategy = assert_strategies_match(&cache, &python, &cache_dir, &revisions_selection(&revisions));
    strategy.execute().unwrap();
    assert!(!payload.exists(), "unreferenced payload should be swept");
    assert!(!manifest.exists(), "manifest of a swept payload should be removed");

    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    assert!(cache.repos.is_empty());
    assert_eq!(cache.size_on_disk, 0);
}

#[tokio::test]
async fn test_interop_rust_delete_files_python_shared_blobs() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);
    let repo_id = shared_xet_repo_id(1);

    python_download(
        &python,
        &cache_dir,
        json!([
            { "repo_id": repo_id, "filename": SHARED_XET_FILE },
            { "repo_id": repo_id, "filename": "tokenizer_config.json" },
        ]),
    );
    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    let shared = cached_file(&cache, &repo_id, SHARED_XET_FILE);
    let payload = shared_store_payload(&cache_dir, &shared.blob_path);

    let strategy = assert_strategies_match(&cache, &python, &cache_dir, &files_selection(&[&shared.file_path]));
    strategy.execute().unwrap();
    assert!(!shared.file_path.exists());
    assert!(!shared.blob_path.exists());
    assert!(!payload.exists(), "unreferenced payload should be swept");

    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    let remaining: Vec<&str> = cached_repo(&cache, &repo_id).revisions[0]
        .files
        .iter()
        .map(|file| file.file_name.as_str())
        .collect();
    assert_eq!(remaining, ["tokenizer_config.json"]);
}

#[tokio::test]
async fn test_interop_python_deletes_rust_cache() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    let cache_dir = base_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);
    let model = client.model(TEST_MODEL_PARTS.0, TEST_MODEL_PARTS.1);

    let older = older_test_model_commit(&client).await;
    model.download_file().filename("config.json").send().await.unwrap();
    model.download_file().filename(".gitattributes").send().await.unwrap();
    model
        .download_file()
        .filename(".gitattributes")
        .revision(&older)
        .send()
        .await
        .unwrap();

    run_py_cache_driver(&python, &cache_dir, "delete", &revisions_selection(&[&older]));
    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    assert!(!revision_hashes(&cache, TEST_MODEL_REPO_ID).contains(&older));
    let local = |filename: &'static str, revision: Option<String>| {
        model
            .download_file()
            .filename(filename)
            .maybe_revision(revision)
            .local_files_only(true)
            .send()
    };
    local(".gitattributes", None).await.unwrap();
    assert!(local(".gitattributes", Some(older.clone())).await.is_err());

    let config = cached_file(&cache, TEST_MODEL_REPO_ID, "config.json").file_path.clone();
    run_py_cache_driver(&python, &cache_dir, "delete", &files_selection(&[&config]));
    let cache = assert_scans_match(&client, &python, &cache_dir).await;
    assert_eq!(cached_repo(&cache, TEST_MODEL_REPO_ID).nb_files, 1);
    assert!(local("config.json", None).await.is_err());
    local(".gitattributes", None).await.unwrap();
}

#[tokio::test]
async fn test_interop_rust_reads_python_shared_blob() {
    let Some(_) = api() else { return };
    let Some(venv_dir) = setup_python_venv() else { return };
    let python = python_bin(venv_dir);
    let base_dir = tempfile::tempdir().unwrap();
    // Python returns paths under the resolved cache dir (`/private/var/...` on macOS).
    let cache_dir = std::fs::canonicalize(base_dir.path()).unwrap().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let client = api_with_cache(&cache_dir);
    let (owner, name) = SHARED_XET_REPOS[0];
    let repo = client.model(owner, name);

    let [python_path] = python_download(
        &python,
        &cache_dir,
        json!([{ "repo_id": shared_xet_repo_id(0), "filename": SHARED_XET_FILE }]),
    )
    .try_into()
    .unwrap();
    let cache = client.scan_cache().send().await.unwrap();
    let blob_path = cached_file(&cache, &shared_xet_repo_id(0), SHARED_XET_FILE).blob_path.clone();
    let payload = shared_store_payload(&cache_dir, &blob_path);

    let local_path = repo
        .download_file()
        .filename(SHARED_XET_FILE)
        .local_files_only(true)
        .send()
        .await
        .unwrap();
    assert_eq!(local_path, python_path);
    assert_eq!(std::fs::read(&local_path).unwrap(), std::fs::read(&payload).unwrap());

    let online_path = repo.download_file().filename(SHARED_XET_FILE).send().await.unwrap();
    assert_eq!(online_path, python_path);
    assert_eq!(shared_store_payload(&cache_dir, &blob_path), payload, "Rust must keep the store link");

    assert_scans_match(&client, &python, &cache_dir).await;
}
