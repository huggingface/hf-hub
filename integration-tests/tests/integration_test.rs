//! Integration tests against the live Hugging Face Hub API.
//!
//! ## Local development
//!
//! Read-only tests: require HF_TOKEN, skip if not set.
//! Write tests: require HF_TOKEN + HF_TEST_WRITE=1, skip otherwise.
//!
//! Run read-only: HF_TOKEN=hf_xxx cargo test -p hf-hub --test integration_test
//! Run all: HF_TOKEN=hf_xxx HF_TEST_WRITE=1 cargo test -p hf-hub --test integration_test
//!
//! ## CI (GITHUB_ACTIONS=true)
//!
//! Read-only tests use HF_PROD_TOKEN against https://huggingface.co.
//! Write tests use HF_CI_TOKEN against https://hub-ci.huggingface.co.
//!
//! Feature-gated tests: enable with --features, e.g.:
//!   HF_TOKEN=hf_xxx cargo test -p hf-hub --all-features --test integration_test

use futures::StreamExt;
use hf_hub::repository::*;
use hf_hub::{HFClient, HFClientBuilder, HFError, HFRepository, RepoTypeDataset, RepoTypeModel, RepoTypeSpace};
use integration_tests::test_utils::*;

fn api() -> Option<HFClient> {
    if is_ci() {
        let token = std::env::var(HF_CI_TOKEN).ok()?;
        Some(build_client(&token, HUB_CI_ENDPOINT))
    } else {
        default_api()
    }
}

fn prod_api() -> Option<HFClient> {
    if is_ci() {
        let token = resolve_prod_token()?;
        Some(build_client(&token, PROD_ENDPOINT))
    } else {
        default_api()
    }
}

fn default_api() -> Option<HFClient> {
    let token = std::env::var(HF_TOKEN).ok()?;
    let endpoint = std::env::var(HF_ENDPOINT).unwrap_or_else(|_| PROD_ENDPOINT.to_string());
    Some(build_client(&token, &endpoint))
}

fn build_client(token: &str, endpoint: &str) -> HFClient {
    HFClientBuilder::new()
        .token(token)
        .endpoint(endpoint)
        .build()
        .expect("Failed to create HFClient")
}

const TEST_ORG: &str = "huggingface";
const TEST_USER: &str = "julien-c";
const TEST_MODEL_AUTHOR: &str = "openai-community";
const TEST_MODEL_REPO: &str = "hf-internal-testing/tiny-gemma3";
const TEST_SPACE_REPO: (&str, &str) = ("huggingface-projects", "diffusers-gallery");
const TEST_SPACE_INFO_REPO: &str = "HuggingFaceFW/blogpost-fineweb-v1";
const TEST_DATASET_REPO: &str = "hf-internal-testing/cats_vs_dogs_sample";

/// Cached whoami username, fetched once and reused across write tests.
async fn cached_username() -> &'static str {
    static USERNAME: tokio::sync::OnceCell<String> = tokio::sync::OnceCell::const_new();
    USERNAME
        .get_or_init(|| async {
            let client = api().expect("API client required for cached_username");
            client.whoami().send().await.expect("whoami failed").username
        })
        .await
}

/// Create an HFRepository<RepoTypeModel> handle from a full `owner/name` repo_id string.
fn repo(client: &HFClient, repo_id: &str) -> HFRepository<RepoTypeModel> {
    let (owner, name) = split_id(repo_id);
    client.model(owner, name)
}

/// Create an HFRepository<RepoTypeDataset> handle from a full `owner/name` repo_id string.
fn dataset_repo(client: &HFClient, repo_id: &str) -> HFRepository<RepoTypeDataset> {
    let (owner, name) = split_id(repo_id);
    client.dataset(owner, name)
}

/// Create an HFRepository<RepoTypeSpace> handle from a full `owner/name` repo_id string.
fn space_repo(client: &HFClient, repo_id: &str) -> HFRepository<RepoTypeSpace> {
    let (owner, name) = split_id(repo_id);
    client.space(owner, name)
}

fn split_id(repo_id: &str) -> (&str, &str) {
    let parts: Vec<&str> = repo_id.splitn(2, '/').collect();
    if parts.len() == 2 {
        (parts[0], parts[1])
    } else {
        ("", repo_id)
    }
}

async fn collect_file_paths<T: RepoType>(test_repo: &HFRepository<T>) -> std::collections::HashSet<String> {
    let stream = test_repo.list_tree().recursive(true).send().unwrap();
    futures::pin_mut!(stream);
    let mut files = std::collections::HashSet::new();
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::File { path, .. } = entry.unwrap() {
            files.insert(path);
        }
    }
    files
}

#[tokio::test]
async fn test_model_info() {
    let Some(client) = prod_api() else { return };
    let model_repo = TEST_MODEL_REPO;
    let info = repo(&client, model_repo).info().send().await.unwrap();
    assert!(info.id.contains("tiny-gemma3"));
}

#[tokio::test]
async fn test_repo_handle_info_and_file_exists() {
    let Some(client) = prod_api() else { return };
    let model_repo = TEST_MODEL_REPO;
    let repo = repo(&client, model_repo);

    let info = repo.info().send().await.unwrap();
    assert_eq!(info.id, model_repo);

    let exists = repo.file_exists().filename("config.json").send().await.unwrap();
    assert!(exists);
}

#[tokio::test]
async fn test_dataset_info() {
    let Some(client) = prod_api() else { return };
    let id = TEST_DATASET_REPO;
    let info = dataset_repo(&client, id).info().send().await.unwrap();
    assert_eq!(info.id, id);
}

#[tokio::test]
async fn test_repo_type_any_info() {
    let Some(client) = prod_api() else { return };

    for (kind_str, repo_id) in [("model", TEST_MODEL_REPO), ("dataset", TEST_DATASET_REPO)] {
        let kind: RepoTypeAny = kind_str.parse().unwrap();
        let (owner, name) = split_id(repo_id);
        let handle = client.repository(kind, owner, name);

        let info = handle.info().send().await.unwrap();
        assert_eq!(info.repo_type(), kind);
        assert_eq!(info.id(), repo_id);
        assert!(info.sha().is_some());
        assert!(info.last_modified().is_some());

        match kind {
            RepoTypeAny::Model => assert!(info.as_model().is_some()),
            RepoTypeAny::Dataset => assert!(info.as_dataset().is_some()),
            _ => unreachable!(),
        }
    }
}

#[tokio::test]
async fn test_repo_exists() {
    let Some(client) = prod_api() else { return };
    assert!(repo(&client, TEST_MODEL_REPO).exists().send().await.unwrap());
    assert!(
        !repo(&client, "this-repo-definitely-does-not-exist-12345")
            .exists()
            .send()
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn test_file_exists() {
    let Some(client) = prod_api() else { return };
    let model_repo = TEST_MODEL_REPO;
    assert!(
        repo(&client, model_repo)
            .file_exists()
            .filename("config.json")
            .send()
            .await
            .unwrap()
    );

    assert!(
        !repo(&client, model_repo)
            .file_exists()
            .filename("nonexistent_file.xyz")
            .send()
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn test_list_models() {
    let Some(client) = prod_api() else { return };
    let author = TEST_MODEL_AUTHOR;
    let stream = client.list_models().author(author).limit(3_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(model) = stream.next().await {
        let model = model.unwrap();
        assert!(model.id.starts_with(&format!("{}/", author)));
        count += 1;
    }
    assert!(count > 0);
}

#[tokio::test]
async fn test_list_models_with_pipeline_tag() {
    let Some(client) = prod_api() else { return };
    let stream = client
        .list_models()
        .pipeline_tag("text-classification")
        .limit(5_usize)
        .send()
        .unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(model) = stream.next().await {
        model.unwrap();
        count += 1;
    }
    assert!(count > 0, "pipeline_tag=text-classification should return at least one model");
}

#[tokio::test]
async fn test_list_models_with_filter_tag() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_models().filter("transformers").limit(5_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(model) = stream.next().await {
        model.unwrap();
        count += 1;
    }
    assert!(count > 0, "filter=transformers should return at least one model");
}

#[tokio::test]
async fn test_list_models_with_search() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_models().search("bert").limit(5_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    let mut any_match = false;
    while let Some(model) = stream.next().await {
        let model = model.unwrap();
        if model.id.to_lowercase().contains("bert") {
            any_match = true;
        }
        count += 1;
    }
    assert!(count > 0, "search=bert should return at least one model");
    assert!(any_match, "at least one returned id should contain the search term");
}

#[tokio::test]
async fn test_list_models_sort_by_downloads() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_models().sort("downloads").full(true).limit(3_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut downloads: Vec<u64> = Vec::new();
    while let Some(model) = stream.next().await {
        let model = model.unwrap();
        if let Some(d) = model.downloads {
            downloads.push(d);
        }
    }
    assert!(!downloads.is_empty(), "sort=downloads with full=true should return populated download counts");
    let sorted = {
        let mut s = downloads.clone();
        s.sort_by(|a, b| b.cmp(a));
        s
    };
    assert_eq!(downloads, sorted, "results should be in descending download order");
}

#[tokio::test]
async fn test_list_models_full_includes_siblings() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_models().full(true).limit(1_usize).send().unwrap();
    futures::pin_mut!(stream);

    let model = stream.next().await.expect("stream should yield at least one model").unwrap();
    let siblings = model.siblings.as_ref().expect("full=true should populate siblings");
    assert!(!siblings.is_empty(), "siblings should not be empty when full=true");
}

#[tokio::test]
async fn test_list_datasets_with_filter() {
    let Some(client) = prod_api() else { return };
    let stream = client
        .list_datasets()
        .filter("task_categories:text-classification")
        .limit(5_usize)
        .send()
        .unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(ds) = stream.next().await {
        ds.unwrap();
        count += 1;
    }
    assert!(count > 0, "filter=task_categories:text-classification should return at least one dataset");
}

#[tokio::test]
async fn test_list_spaces_with_sdk_filter() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_spaces().filter("gradio").limit(5_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    let mut any_with_sdk = false;
    while let Some(space) = stream.next().await {
        let space = space.unwrap();
        if space.sdk.as_deref() == Some("gradio") {
            any_with_sdk = true;
        }
        count += 1;
    }
    assert!(count > 0, "filter=gradio should return at least one Space");
    assert!(any_with_sdk, "expected at least one returned Space to have sdk=gradio");
}

#[tokio::test]
async fn test_list_repo_tree() {
    let Some(client) = prod_api() else { return };
    let r = repo(&client, TEST_MODEL_REPO);
    let stream = r.list_tree().send().unwrap();
    futures::pin_mut!(stream);

    let mut found_config = false;
    while let Some(entry) = stream.next().await {
        let entry = entry.unwrap();
        if let RepoTreeEntry::File { path, .. } = &entry
            && path == "config.json"
        {
            found_config = true;
            break;
        }
    }
    assert!(found_config);
}

#[tokio::test]
async fn test_list_repo_commits() {
    let Some(client) = prod_api() else { return };
    let r = repo(&client, TEST_MODEL_REPO);
    let stream = r.list_commits().send().unwrap();
    futures::pin_mut!(stream);

    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.id.is_empty());
    assert!(!first.title.is_empty());
}

#[tokio::test]
async fn test_list_repo_refs() {
    let Some(client) = prod_api() else { return };
    let refs = repo(&client, TEST_MODEL_REPO).list_refs().send().await.unwrap();
    assert!(!refs.branches.is_empty());
    // "main" branch should exist
    assert!(refs.branches.iter().any(|b| b.name == "main"));
}

#[tokio::test]
async fn test_revision_exists() {
    let Some(client) = prod_api() else { return };
    let model_repo = TEST_MODEL_REPO;
    assert!(
        repo(&client, model_repo)
            .revision_exists()
            .revision("main")
            .send()
            .await
            .unwrap()
    );

    assert!(
        !repo(&client, model_repo)
            .revision_exists()
            .revision("nonexistent-branch-xyz")
            .send()
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn test_download_file() {
    let Some(client) = prod_api() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = repo(&client, TEST_MODEL_REPO)
        .download_file()
        .filename("config.json")
        .local_dir(dir.path().to_path_buf())
        .send()
        .await
        .unwrap();
    assert!(path.exists());
    let content = std::fs::read_to_string(&path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert!(json.get("model_type").is_some());
}

// --- User operations ---

#[tokio::test]
async fn test_whoami() {
    let Some(client) = api() else { return };
    let user = client.whoami().send().await.unwrap();
    assert!(!user.username.is_empty());
}

#[tokio::test]
async fn test_user_overview() {
    let Some(client) = prod_api() else { return };
    let username = TEST_USER;
    let user = client.user_overview().username(username).send().await.unwrap();
    assert_eq!(user.username, username);
}

#[tokio::test]
async fn test_organization_overview() {
    let Some(client) = prod_api() else { return };
    let org_name = TEST_ORG;
    let org = client.organization_overview().organization(org_name).send().await.unwrap();
    assert_eq!(org.name, org_name);
}

#[tokio::test]
async fn test_list_user_followers() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_user_followers().username(TEST_USER).send().unwrap();
    futures::pin_mut!(stream);
    let first = stream.next().await;
    assert!(first.is_some());
    first.unwrap().unwrap();
}

#[tokio::test]
async fn test_list_user_following() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_user_following().username(TEST_USER).send().unwrap();
    futures::pin_mut!(stream);
    let first = stream.next().await;
    assert!(first.is_some());
    first.unwrap().unwrap();
}

#[tokio::test]
async fn test_list_organization_members() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_organization_members().organization(TEST_ORG).send().unwrap();
    futures::pin_mut!(stream);
    let first = stream.next().await;
    assert!(first.is_some());
    first.unwrap().unwrap();
}

// --- Additional repo info tests ---

#[tokio::test]
async fn test_space_info() {
    let Some(client) = prod_api() else { return };
    let id = TEST_SPACE_INFO_REPO;
    let info = space_repo(&client, id).info().send().await.unwrap();
    assert_eq!(info.id, id);
}

#[tokio::test]
async fn test_list_datasets() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_datasets().author(TEST_ORG).limit(3_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(ds) = stream.next().await {
        ds.unwrap();
        count += 1;
    }
    assert!(count > 0);
}

#[tokio::test]
async fn test_list_spaces() {
    let Some(client) = prod_api() else { return };
    let stream = client.list_spaces().author(TEST_ORG).limit(3_usize).send().unwrap();
    futures::pin_mut!(stream);

    let mut count = 0;
    while let Some(space) = stream.next().await {
        space.unwrap();
        count += 1;
    }
    assert!(count > 0);
}

// --- File info tests ---

#[tokio::test]
async fn test_get_paths_info() {
    let Some(client) = prod_api() else { return };
    let entries = repo(&client, TEST_MODEL_REPO)
        .get_paths_info()
        .paths(vec!["config.json".to_string(), "README.md".to_string()])
        .send()
        .await
        .unwrap();
    assert_eq!(entries.len(), 2);
    let paths: Vec<String> = entries
        .iter()
        .map(|e| match e {
            RepoTreeEntry::File { path, .. } => path.clone(),
            RepoTreeEntry::Directory { path, .. } => path.clone(),
        })
        .collect();
    assert!(paths.contains(&"config.json".to_string()));
    assert!(paths.contains(&"README.md".to_string()));
}

#[tokio::test]
async fn test_get_paths_info_mixed_inputs() {
    let Some(client) = prod_api() else { return };
    let r = repo(&client, TEST_MODEL_REPO);

    // Find an actual directory in the repo tree so the test isn't pinned to a specific
    // layout. tiny-gemma3 has subdirectories (e.g., `1_Pooling`); fall back gracefully if
    // it doesn't.
    let stream = r.list_tree().recursive(false).send().unwrap();
    futures::pin_mut!(stream);
    let mut directory_path: Option<String> = None;
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::Directory { path, .. } = entry.unwrap() {
            directory_path = Some(path);
            break;
        }
    }

    let mut requested = vec!["config.json".to_string(), "this-path-does-not-exist.bin".to_string()];
    if let Some(ref dir) = directory_path {
        requested.push(dir.clone());
    }
    let entries = r.get_paths_info().paths(requested.clone()).send().await.unwrap();

    // The Hub silently drops missing paths, so we expect the file plus any directory we asked about.
    let expected_count = if directory_path.is_some() { 2 } else { 1 };
    assert_eq!(entries.len(), expected_count, "got {entries:?}");

    let returned_paths: Vec<&str> = entries
        .iter()
        .map(|e| match e {
            RepoTreeEntry::File { path, .. } => path.as_str(),
            RepoTreeEntry::Directory { path, .. } => path.as_str(),
        })
        .collect();
    assert!(returned_paths.contains(&"config.json"));
    assert!(!returned_paths.contains(&"this-path-does-not-exist.bin"));
    if let Some(ref dir) = directory_path {
        assert!(returned_paths.contains(&dir.as_str()));
        let dir_entry = entries
            .iter()
            .find(|e| matches!(e, RepoTreeEntry::Directory { path, .. } if path == dir));
        assert!(dir_entry.is_some(), "expected RepoTreeEntry::Directory for {dir}");
    }
}

#[tokio::test]
async fn test_get_paths_info_returns_lfs_metadata() {
    let Some(client) = prod_api() else { return };
    let r = repo(&client, TEST_MODEL_REPO);

    // Discover a file that has either LFS or Xet metadata so we have something concrete to assert.
    let stream = r.list_tree().recursive(true).expand(true).send().unwrap();
    futures::pin_mut!(stream);
    let mut large_file: Option<String> = None;
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::File {
            path, lfs, xet_hash, ..
        } = entry.unwrap()
            && (lfs.is_some() || xet_hash.is_some())
        {
            large_file = Some(path);
            break;
        }
    }
    let Some(filepath) = large_file else {
        eprintln!("skipping: no LFS/xet-backed file found in {TEST_MODEL_REPO}");
        return;
    };

    let entries = r.get_paths_info().paths(vec![filepath.clone()]).send().await.unwrap();
    assert_eq!(entries.len(), 1);
    match &entries[0] {
        RepoTreeEntry::File {
            path, lfs, xet_hash, ..
        } => {
            assert_eq!(path, &filepath);
            assert!(
                lfs.is_some() || xet_hash.is_some(),
                "expected LFS or xet metadata for {filepath}, got entry without either",
            );
        },
        other => panic!("expected File entry, got {other:?}"),
    }
}

#[tokio::test]
async fn test_get_file_metadata() {
    let Some(client) = prod_api() else { return };
    let meta = repo(&client, TEST_MODEL_REPO)
        .get_file_metadata()
        .filepath("config.json")
        .send()
        .await
        .unwrap();
    assert_eq!(meta.filename, "config.json");
    assert!(!meta.etag.is_empty());
    assert!(!meta.commit_hash.is_empty());
    assert!(meta.file_size > 0);
}

#[tokio::test]
async fn test_get_file_metadata_with_revision() {
    let Some(client) = prod_api() else { return };
    let model = repo(&client, TEST_MODEL_REPO);
    let meta_default = model.get_file_metadata().filepath("config.json").send().await.unwrap();
    let meta_main = model
        .get_file_metadata()
        .filepath("config.json")
        .revision("main")
        .send()
        .await
        .unwrap();
    assert_eq!(meta_default.commit_hash, meta_main.commit_hash);
    assert_eq!(meta_default.etag, meta_main.etag);

    let pinned = model
        .get_file_metadata()
        .filepath("config.json")
        .revision(&meta_main.commit_hash)
        .send()
        .await
        .unwrap();
    assert_eq!(pinned.commit_hash, meta_main.commit_hash);
}

#[tokio::test]
async fn test_get_file_metadata_missing() {
    let Some(client) = prod_api() else { return };
    let err = repo(&client, TEST_MODEL_REPO)
        .get_file_metadata()
        .filepath("this-file-does-not-exist.bin")
        .send()
        .await
        .unwrap_err();
    match err {
        hf_hub::HFError::EntryNotFound { path, .. } => {
            assert_eq!(path, "this-file-does-not-exist.bin");
        },
        other => panic!("expected EntryNotFound, got {other:?}"),
    }
}

#[tokio::test]
async fn test_get_file_metadata_bogus_revision() {
    let Some(client) = prod_api() else { return };
    let err = repo(&client, TEST_MODEL_REPO)
        .get_file_metadata()
        .filepath("config.json")
        .revision("definitely-not-a-real-revision-xyz")
        .send()
        .await
        .unwrap_err();
    // The HEAD endpoint returns 404 either for a missing entry or a missing revision; both
    // are reasonable mappings.
    assert!(
        matches!(
            err,
            hf_hub::HFError::EntryNotFound { .. }
                | hf_hub::HFError::RevisionNotFound { .. }
                | hf_hub::HFError::Http { .. }
        ),
        "unexpected error variant: {err:?}",
    );
}

// --- Commit and diff tests ---

#[tokio::test]
async fn test_get_commit_diff() {
    let Some(client) = prod_api() else { return };

    let gpt2 = repo(&client, TEST_MODEL_REPO);
    let stream = gpt2.list_commits().send().unwrap();
    futures::pin_mut!(stream);

    let first = stream.next().await.unwrap().unwrap();
    let second = stream.next().await.unwrap().unwrap();

    let diff = gpt2
        .get_commit_diff()
        .compare(&format!("{}..{}", second.id, first.id))
        .send()
        .await
        .unwrap();
    assert!(!diff.is_empty());
}

#[tokio::test]
async fn test_get_raw_diff() {
    let Some(client) = prod_api() else { return };

    let gpt2 = repo(&client, TEST_MODEL_REPO);
    let stream = gpt2.list_commits().send().unwrap();
    futures::pin_mut!(stream);

    let first = stream.next().await.unwrap().unwrap();
    let second = stream.next().await.unwrap().unwrap();

    let raw = gpt2
        .get_raw_diff()
        .compare(&format!("{}..{}", second.id, first.id))
        .send()
        .await
        .unwrap();
    assert!(!raw.is_empty());
}

#[tokio::test]
async fn test_diff_against_empty_tree_all_additions() {
    let Some(client) = prod_api() else { return };

    const GIT_EMPTY_TREE_HASH: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";
    const ZERO_BLOB_ID: &str = "0000000000000000000000000000000000000000";

    let test_cases: Vec<(&str, &str)> = vec![
        ("hf-internal-testing/fixtures_ocr", "28fe12cdf7816b5dde94e22051b2ec8dc74267b7"),
        ("hf-internal-testing/example-documents", "5a0a43c6006b31a6ddbfac7d69234925741a40f6"),
        ("hf-internal-testing/dummy_image_text_data", "d5acb3a48d3127b59457e627c6dce975c20675b0"),
    ];

    for (repo_id, revision) in &test_cases {
        let dataset = dataset_repo(&client, repo_id);
        let stream = dataset
            .get_raw_diff_stream()
            .compare(format!("{GIT_EMPTY_TREE_HASH}..{revision}"))
            .send()
            .await
            .expect("get_raw_diff_stream failed");

        let diffs: Vec<_> = stream.map(|r| r.expect("stream item error")).collect().await;

        assert!(!diffs.is_empty(), "[{repo_id}] diff should not be empty");

        for diff in &diffs {
            assert_eq!(
                diff.status,
                hf_hub::repository::GitStatus::Addition,
                "[{repo_id}] file '{}' should be an Addition, got {:?}",
                diff.file_path,
                diff.status,
            );
            assert!(!diff.file_path.is_empty(), "[{repo_id}] file_path should not be empty");
            assert!(
                !diff.new_blob_id.is_empty(),
                "[{repo_id}] new_blob_id should not be empty for '{}'",
                diff.file_path,
            );
            assert_eq!(
                diff.old_blob_id, ZERO_BLOB_ID,
                "[{repo_id}] old_blob_id for '{}' should be all zeros, got '{}'",
                diff.file_path, diff.old_blob_id,
            );
        }
    }
}

// --- Write operation tests (require HF_TEST_WRITE=1) ---

#[tokio::test]
async fn test_create_and_delete_repo() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }

    let username = cached_username().await;

    let repo_id = format!("{}/hf-hub-test-{}", username, uuid_v4_short());

    // Create
    let url = client
        .create_repository()
        .repo_type(RepoTypeModel)
        .repo_id(&repo_id)
        .private(true)
        .exist_ok(true)
        .send()
        .await
        .unwrap();
    assert!(url.url.contains(&repo_id));

    // Upload a file
    let test_repo = repo(&client, &repo_id);
    let commit = test_repo
        .upload_file()
        .source(AddSource::bytes(b"hello world".as_slice()))
        .path_in_repo("test.txt")
        .commit_message("test upload")
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());

    // Verify file exists
    assert!(test_repo.file_exists().filename("test.txt").send().await.unwrap());

    // Delete repo
    client
        .delete_repository()
        .repo_type(RepoTypeModel)
        .repo_id(&repo_id)
        .send()
        .await
        .unwrap();
}

fn uuid_v4_short() -> String {
    format!("{:016x}", rand::random::<u64>())
}

async fn create_test_repo(client: &HFClient) -> String {
    let username = cached_username().await;
    let repo_id = format!("{}/hf-hub-test-{}", username, uuid_v4_short());
    client
        .create_repository()
        .repo_type(RepoTypeModel)
        .repo_id(&repo_id)
        .private(true)
        .exist_ok(false)
        .send()
        .await
        .expect("create_repo failed");

    let test_repo = repo(client, &repo_id);
    test_repo
        .upload_file()
        .source(AddSource::bytes(b"initial content".as_slice()))
        .path_in_repo("README.md")
        .commit_message("initial commit")
        .send()
        .await
        .expect("seed upload failed");

    repo_id
}

async fn delete_test_repo(client: &HFClient, repo_id: &str) {
    let _ = client
        .delete_repository()
        .repo_type(RepoTypeModel)
        .repo_id(repo_id)
        .send()
        .await;
}

#[tokio::test]
async fn test_create_commit() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    let commit = test_repo
        .create_commit()
        .operations(vec![
            CommitOperation::add_bytes("file_a.txt", b"content a".to_vec()),
            CommitOperation::add_bytes("file_b.txt", b"content b".to_vec()),
        ])
        .commit_message("add two files")
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());

    let files = collect_file_paths(&test_repo).await;
    assert!(files.contains("file_a.txt"));
    assert!(files.contains("file_b.txt"));

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_upload_folder() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("hello.txt"), "hello").unwrap();
    std::fs::create_dir_all(dir.path().join("subdir")).unwrap();
    std::fs::write(dir.path().join("subdir/nested.txt"), "nested").unwrap();

    let test_repo = repo(&client, &repo_id);
    let commit = test_repo
        .upload_folder()
        .folder_path(dir.path().to_path_buf())
        .commit_message("upload folder")
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());

    let files = collect_file_paths(&test_repo).await;
    assert!(files.contains("hello.txt"));
    assert!(files.contains("subdir/nested.txt"));

    delete_test_repo(&client, &repo_id).await;
}

async fn count_commits<T: RepoType>(test_repo: &HFRepository<T>, revision: &str) -> usize {
    let stream = test_repo.list_commits().revision(revision).send().unwrap();
    futures::pin_mut!(stream);
    let mut count = 0;
    while let Some(commit) = stream.next().await {
        commit.unwrap();
        count += 1;
    }
    count
}

fn write_many_small_files(dir: &std::path::Path, count: usize) {
    for i in 0..count {
        std::fs::write(dir.join(format!("f{i}.txt")), format!("content {i}")).unwrap();
    }
}

#[tokio::test]
async fn test_upload_folder_multi_commit() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;
    let test_repo = repo(&client, &repo_id);

    // The initial batch holds 250 files, so 300 files force at least two commits.
    let dir = tempfile::tempdir().unwrap();
    write_many_small_files(dir.path(), 300);

    let commits_before = count_commits(&test_repo, "main").await;
    let commit = test_repo
        .upload_folder()
        .folder_path(dir.path().to_path_buf())
        .commit_message("multi-commit upload")
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());

    let commits_after = count_commits(&test_repo, "main").await;
    assert!(
        commits_after >= commits_before + 2,
        "expected multiple commits (before={commits_before}, after={commits_after})"
    );

    let files = collect_file_paths(&test_repo).await;
    assert_eq!(files.iter().filter(|p| p.ends_with(".txt")).count(), 300);

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_upload_operations_multi_commit() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;
    let test_repo = repo(&client, &repo_id);

    // The initial batch holds 250 files, so 300 operations force at least two commits.
    let operations = futures::stream::iter(
        (0..300).map(|i| Ok(UploadOperation::bytes(format!("f{i}.txt"), format!("content {i}").into_bytes()))),
    );

    let commits_before = count_commits(&test_repo, "main").await;
    let commit = test_repo
        .upload_operations()
        .operations(operations)
        .commit_message("multi-commit stream upload")
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());

    let commits_after = count_commits(&test_repo, "main").await;
    assert!(
        commits_after >= commits_before + 2,
        "expected multiple commits (before={commits_before}, after={commits_after})"
    );

    let files = collect_file_paths(&test_repo).await;
    assert_eq!(files.iter().filter(|p| p.ends_with(".txt")).count(), 300);

    let rejected = test_repo
        .upload_operations()
        .operations(futures::stream::iter([Ok(UploadOperation::bytes(".git/config", b"x".as_slice()))]))
        .send()
        .await;
    assert!(matches!(rejected, Err(HFError::InvalidParameter(_))));

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_upload_folder_multi_commit_create_pr() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;
    let test_repo = repo(&client, &repo_id);

    let dir = tempfile::tempdir().unwrap();
    write_many_small_files(dir.path(), 300);

    let commit = test_repo
        .upload_folder()
        .folder_path(dir.path().to_path_buf())
        .commit_message("pr multi-commit")
        .create_pr(true)
        .send()
        .await
        .unwrap();
    let pr_num = commit.pr_num.expect("a pull request should have been opened");
    assert!(commit.pr_url.is_some());

    let pr_revision = format!("refs/pr/{pr_num}");
    let stream = test_repo
        .list_tree()
        .revision(pr_revision.clone())
        .recursive(true)
        .send()
        .unwrap();
    futures::pin_mut!(stream);
    let mut txt_count = 0;
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::File { path, .. } = entry.unwrap()
            && path.ends_with(".txt")
        {
            txt_count += 1;
        }
    }
    assert_eq!(txt_count, 300, "all files should land on {pr_revision}");

    let main_files = collect_file_paths(&test_repo).await;
    assert!(!main_files.iter().any(|p| p.ends_with(".txt")), "main should be untouched");

    delete_test_repo(&client, &repo_id).await;
}

const LFS_TEST_FILE_SIZE: usize = 3 * 1024 * 1024;

fn lfs_test_content(index: usize) -> Vec<u8> {
    (0..LFS_TEST_FILE_SIZE)
        .map(|offset| (offset.wrapping_mul(31) ^ index.wrapping_mul(7919)) as u8)
        .collect()
}

/// Uploads a folder whose LFS (`*.bin`) files sort into both the first and the last of at least
/// two commits, then checks every file landed on `revision` (or on the opened PR) intact.
async fn upload_folder_with_lfs_files_across_commits(create_pr: bool) {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;
    let test_repo = repo(&client, &repo_id);

    // The initial batch holds 250 files, so 300 text files force at least two commits.
    let dir = tempfile::tempdir().unwrap();
    write_many_small_files(dir.path(), 300);
    let mut lfs_files = Vec::new();
    for (index, subdir) in ["a_weights", "z_weights"].into_iter().enumerate() {
        std::fs::create_dir_all(dir.path().join(subdir)).unwrap();
        let path = format!("{subdir}/model.bin");
        let content = lfs_test_content(index);
        std::fs::write(dir.path().join(&path), &content).unwrap();
        lfs_files.push((path, content));
    }

    let commits_before = count_commits(&test_repo, "main").await;
    let commit = test_repo
        .upload_folder()
        .folder_path(dir.path().to_path_buf())
        .commit_message("multi-commit upload with LFS files")
        .create_pr(create_pr)
        .send()
        .await
        .unwrap();
    assert!(commit.commit_oid.is_some());
    let revision = if create_pr {
        let pr_num = commit.pr_num.expect("a pull request should have been opened");
        assert!(commit.pr_url.is_some());
        format!("refs/pr/{pr_num}")
    } else {
        "main".to_string()
    };

    let commits_after = count_commits(&test_repo, &revision).await;
    assert!(
        commits_after >= commits_before + 2,
        "expected multiple commits on {revision} (before={commits_before}, after={commits_after})"
    );

    let stream = test_repo.list_tree().revision(revision.clone()).recursive(true).send().unwrap();
    futures::pin_mut!(stream);
    let mut txt_count = 0;
    let mut lfs_entries = std::collections::HashMap::new();
    while let Some(entry) = stream.next().await {
        if let RepoTreeEntry::File { path, size, lfs, .. } = entry.unwrap() {
            if path.ends_with(".txt") {
                txt_count += 1;
            } else if path.ends_with(".bin") {
                lfs_entries.insert(path, (size, lfs));
            }
        }
    }
    assert_eq!(txt_count, 300, "all text files should land on {revision}");
    for (path, content) in &lfs_files {
        let (size, lfs) = lfs_entries.get(path).unwrap_or_else(|| panic!("{path} missing on {revision}"));
        assert_eq!(*size, content.len() as u64, "{path}");
        let lfs = lfs.as_ref().unwrap_or_else(|| panic!("{path} should be stored as LFS"));
        assert_eq!(lfs.sha256.as_deref(), Some(sha256_hex(content).as_str()), "{path}");
    }

    let text = test_repo
        .download_file_to_bytes()
        .filename("f7.txt")
        .revision(revision.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(text.as_ref(), b"content 7");

    if create_pr {
        let main_files = collect_file_paths(&test_repo).await;
        assert!(!main_files.iter().any(|p| p.ends_with(".txt") || p.ends_with(".bin")), "main should be untouched");
    }

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_upload_folder_multi_commit_with_lfs_files() {
    upload_folder_with_lfs_files_across_commits(false).await;
}

#[tokio::test]
async fn test_upload_folder_multi_commit_with_lfs_files_create_pr() {
    upload_folder_with_lfs_files_across_commits(true).await;
}

#[tokio::test]
async fn test_delete_file() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo
        .upload_file()
        .source(AddSource::bytes(b"to delete".as_slice()))
        .path_in_repo("deleteme.txt")
        .commit_message("add file to delete")
        .send()
        .await
        .unwrap();

    test_repo
        .delete_file()
        .path_in_repo("deleteme.txt")
        .commit_message("delete file")
        .send()
        .await
        .unwrap();

    assert!(!test_repo.file_exists().filename("deleteme.txt").send().await.unwrap());

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_delete_folder() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo
        .create_commit()
        .operations(vec![
            CommitOperation::add_bytes("folder/a.txt", b"a".to_vec()),
            CommitOperation::add_bytes("folder/b.txt", b"b".to_vec()),
        ])
        .commit_message("add folder")
        .send()
        .await
        .unwrap();

    test_repo
        .delete_folder()
        .path_in_repo("folder")
        .commit_message("delete folder")
        .send()
        .await
        .unwrap();

    assert!(!test_repo.file_exists().filename("folder/a.txt").send().await.unwrap());

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_create_and_delete_branch() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo.create_branch().branch("test-branch").send().await.unwrap();

    let refs = test_repo.list_refs().send().await.unwrap();
    assert!(refs.branches.iter().any(|b| b.name == "test-branch"));

    test_repo.delete_branch().branch("test-branch").send().await.unwrap();

    let refs = test_repo.list_refs().send().await.unwrap();
    assert!(!refs.branches.iter().any(|b| b.name == "test-branch"));

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_create_empty_branch() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo
        .create_branch()
        .branch("empty-branch")
        .empty(true)
        .send()
        .await
        .unwrap();

    let refs = test_repo.list_refs().send().await.unwrap();
    assert!(refs.branches.iter().any(|b| b.name == "empty-branch"));

    let tree = test_repo.list_tree().revision("empty-branch").recursive(true).send().unwrap();
    futures::pin_mut!(tree);
    assert!(tree.next().await.is_none());

    let commits = test_repo.list_commits().revision("empty-branch").send().unwrap();
    futures::pin_mut!(commits);
    let initial = commits.next().await.unwrap().unwrap();
    assert!(initial.parents.is_empty());
    assert!(commits.next().await.is_none());

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_delete_branch_missing_returns_error() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    let err = test_repo
        .delete_branch()
        .branch("definitely-not-a-real-branch-xyz")
        .send()
        .await
        .unwrap_err();
    assert!(
        matches!(err, hf_hub::HFError::RepoNotFound { .. } | hf_hub::HFError::Http { .. }),
        "unexpected error variant: {err:?}",
    );

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_delete_tag_missing_returns_error() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    let err = test_repo
        .delete_tag()
        .tag("definitely-not-a-real-tag-xyz")
        .send()
        .await
        .unwrap_err();
    assert!(
        matches!(err, hf_hub::HFError::RepoNotFound { .. } | hf_hub::HFError::Http { .. }),
        "unexpected error variant: {err:?}",
    );

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_create_tag_invalid_name_returns_error() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    // Tag names with whitespace/control characters are rejected by the Hub.
    let err = test_repo.create_tag().tag("invalid tag with spaces").send().await.unwrap_err();
    // The Hub may return 400 (Http) or 422 (Http) — assert it's a non-success error.
    assert!(
        matches!(
            err,
            hf_hub::HFError::Http { .. } | hf_hub::HFError::Conflict { .. } | hf_hub::HFError::RepoNotFound { .. }
        ),
        "unexpected error variant: {err:?}",
    );

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_create_and_delete_tag() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo.create_tag().tag("v1.0").send().await.unwrap();

    let refs = test_repo.list_refs().send().await.unwrap();
    assert!(refs.tags.iter().any(|t| t.name == "v1.0"));

    test_repo.delete_tag().tag("v1.0").send().await.unwrap();

    let refs = test_repo.list_refs().send().await.unwrap();
    assert!(!refs.tags.iter().any(|t| t.name == "v1.0"));

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_update_repo_settings() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let repo_id = create_test_repo(&client).await;

    let test_repo = repo(&client, &repo_id);
    test_repo
        .update_settings()
        .description("test description from integration test")
        .send()
        .await
        .unwrap();

    // Verify we can still get info after update
    let _info = test_repo.info().send().await.unwrap();

    delete_test_repo(&client, &repo_id).await;
}

#[tokio::test]
async fn test_move_repo() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let username = cached_username().await;
    let original_name = format!("{}/hf-hub-move-src-{}", username, uuid_v4_short());
    let new_name = format!("{}/hf-hub-move-dst-{}", username, uuid_v4_short());

    client
        .create_repository()
        .repo_type(RepoTypeModel)
        .repo_id(&original_name)
        .private(true)
        .send()
        .await
        .unwrap();

    client
        .move_repository()
        .repo_type(RepoTypeModel)
        .from_id(&original_name)
        .to_id(&new_name)
        .send()
        .await
        .unwrap();

    assert!(repo(&client, &new_name).exists().send().await.unwrap());

    client
        .delete_repository()
        .repo_type(RepoTypeModel)
        .repo_id(&new_name)
        .send()
        .await
        .unwrap();
}

// =============================================================================
// Spaces management tests
// =============================================================================

#[tokio::test]
async fn test_get_space_runtime() {
    let Some(client) = prod_api() else { return };
    let (owner, name) = TEST_SPACE_REPO;
    let space = client.space(owner, name);
    let runtime = space.runtime().send().await.unwrap();
    assert!(!runtime.stage.is_empty());
}

#[tokio::test]
async fn test_duplicate_space() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let username = cached_username().await;

    // Create a minimal source space to duplicate.
    let source_id = format!("{}/hub-rust-test-dup-src-{}", username, uuid_v4_short());
    client
        .create_repository()
        .repo_type(RepoTypeSpace)
        .repo_id(&source_id)
        .private(true)
        .space_sdk("static")
        .send()
        .await
        .unwrap();

    let to_id = format!("{}/hub-rust-test-dup-space-{}", username, uuid_v4_short());
    let (owner, name) = source_id.split_once('/').unwrap();
    let source = client.space(owner, name);
    let result = source
        .duplicate()
        .to_id(&to_id)
        .private(true)
        .hardware("cpu-basic")
        .send()
        .await
        .unwrap();
    assert!(result.url.contains(&to_id));

    // Clean up both spaces.
    let _ = client.delete_repository().repo_type(RepoTypeSpace).repo_id(&to_id).send().await;
    let _ = client
        .delete_repository()
        .repo_type(RepoTypeSpace)
        .repo_id(&source_id)
        .send()
        .await;
}

#[tokio::test]
async fn test_space_secrets_and_variables() {
    let Some(client) = api() else { return };
    if !write_enabled() {
        return;
    }
    let username = cached_username().await;
    let space = client.space(username, format!("hub-rust-test-space-{}", uuid_v4_short()));
    client
        .create_repository()
        .repo_type(RepoTypeSpace)
        .repo_id(&space.repo_path())
        .private(true)
        .space_sdk("static")
        .send()
        .await
        .unwrap();

    space
        .add_secret()
        .key("TEST_SECRET")
        .value("secret_value")
        .send()
        .await
        .unwrap();

    space.delete_secret().key("TEST_SECRET").send().await.unwrap();

    space.add_variable().key("TEST_VAR").value("var_value").send().await.unwrap();

    space.delete_variable().key("TEST_VAR").send().await.unwrap();

    let _ = client
        .delete_repository()
        .repo_type(RepoTypeSpace)
        .repo_id(&space.repo_path())
        .send()
        .await;
}
