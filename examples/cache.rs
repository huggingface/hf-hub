//! Local cache management: scan the cache, then delete cached revisions.
//!
//! Uses a temporary cache directory so the real cache is left untouched.
//! Run: cargo run -p examples --example cache

use hf_hub::HFClient;

#[tokio::main]
async fn main() -> hf_hub::HFResult<()> {
    let cache_dir = tempfile::tempdir()?;
    let client = HFClient::builder().cache_dir(cache_dir.path()).build()?;
    client
        .model("openai-community", "gpt2")
        .download_file()
        .filename("config.json")
        .send()
        .await?;

    let cache = client.scan_cache().send().await?;
    println!("Cache at {} uses {} bytes", cache.cache_dir.display(), cache.size_on_disk);
    let mut revisions = Vec::new();
    for repo in &cache.repos {
        for revision in &repo.revisions {
            println!(
                "  {} {} @ {} refs={:?} ({} bytes)",
                repo.repo_type, repo.repo_id, revision.commit_hash, revision.refs, revision.size_on_disk
            );
            revisions.push(revision.commit_hash.clone());
        }
    }

    let strategy = cache.delete_revisions(&revisions);
    println!("Deleting {} revision(s) will free {} bytes", revisions.len(), strategy.expected_freed_size);
    tokio::task::spawn_blocking(move || strategy.execute())
        .await
        .map_err(|e| hf_hub::HFError::Other(e.to_string()))??;

    Ok(())
}
