//! Synchronous local cache management using HFClientSync.
//!
//! Uses a temporary cache directory so the real cache is left untouched.
//! Run: cargo run -p examples --features blocking --example blocking_cache

use hf_hub::{HFClient, HFClientSync};

fn main() -> hf_hub::HFResult<()> {
    let cache_dir = tempfile::tempdir()?;
    let client = HFClientSync::from_inner(HFClient::builder().cache_dir(cache_dir.path()).build()?)?;
    let model = client.model("openai-community", "gpt2");

    let path = model.download_file().filename("config.json").send()?;
    println!("Downloaded {}", path.display());

    let cache = client.scan_cache().send()?;
    for repo in &cache.repos {
        for revision in &repo.revisions {
            println!("  {} @ {} refs={:?}", repo.repo_id, revision.commit_hash, revision.refs);
            let deleted = model.delete_cached_revision().revision(revision.commit_hash.clone()).send()?;
            println!("  freed {} bytes (repo folder removed: {})", deleted.freed_size, deleted.repo_removed);
        }
    }

    Ok(())
}
