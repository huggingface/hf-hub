//! Local cache management: scan the cache, then delete cached revisions.
//!
//! Uses a temporary cache directory so the real cache is left untouched.
//! Run: cargo run -p examples --example cache

use hf_hub::HFClient;

#[tokio::main]
async fn main() -> hf_hub::HFResult<()> {
    let cache_dir = tempfile::tempdir()?;
    let client = HFClient::builder().cache_dir(cache_dir.path()).build()?;
    let model = client.model("openai-community", "gpt2");

    model.download_file().filename("config.json").send().await?;

    let cache = client.scan_cache().send().await?;
    println!("Cache at {} uses {} bytes", cache.cache_dir.display(), cache.size_on_disk);
    for repo in &cache.repos {
        for revision in &repo.revisions {
            println!(
                "  {} {} @ {} refs={:?} ({} bytes)",
                repo.repo_type, repo.repo_id, revision.commit_hash, revision.refs, revision.size_on_disk
            );
        }
    }

    // A ref name such as "main" is resolved through the cache; a commit hash works too.
    let deleted = model.delete_cached_revision().revision("main").send().await?;
    println!("Freed {} bytes (repo folder removed: {})", deleted.freed_size, deleted.repo_removed);

    Ok(())
}
