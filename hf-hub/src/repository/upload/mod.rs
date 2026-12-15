//! Repository commit, upload, and delete builders.
//!
//! Builders on [`HFRepository`] for mutating repo contents. Every change except `upload_folder` goes
//! through a single commit:
//!
//! - [`HFRepository::create_commit`] — low-level: arbitrary mix of [`CommitOperation`] entries in one commit.
//! - [`HFRepository::upload_file`] — upload one file (bytes or local path) as a single-add commit.
//! - [`HFRepository::upload_folder`] — recursively upload a local folder, with allow/ignore globs matched against
//!   `folder_path`-relative paths and `delete_patterns` globs matched against remote paths relative to `path_in_repo`.
//!   Large folders are split across several commits.
//! - [`HFRepository::delete_file`] / [`HFRepository::delete_folder`] — single-delete and recursive-delete commits.
//!
//! See each builder's docs for the exact path / glob format rules.

#[cfg(not(target_family = "wasm"))]
mod pipeline;
#[cfg(not(target_family = "wasm"))]
mod walk;

use std::collections::HashMap;
use std::fmt::Write as _;
#[cfg(not(target_family = "wasm"))]
use std::io::Read;
#[cfg(not(target_family = "wasm"))]
use std::path::PathBuf;

use base64::Engine;
use bon::bon;
use futures::stream::StreamExt;
#[cfg(not(target_family = "wasm"))]
use sha1::Sha1;
use sha2::{Digest, Sha256};
use xet::xet_session::Sha256Policy;

use super::{AddSource, CommitInfo, CommitOperation, HFRepository, RepoTreeEntry, RepoType};
use crate::client::encode_ref;
use crate::error::{HFError, HFResult};
use crate::progress::{EmitEvent, Progress, UploadEvent};
use crate::retry::RetryConfig;
use crate::{constants, retry};

/// Internal options struct for [`HFRepository::create_commit`]. Built by the bon-generated
/// `create_commit()` builder.
struct CreateCommitParams<'a> {
    operations: &'a [CommitOperation],
    commit_message: String,
    commit_description: Option<String>,
    revision: Option<String>,
    create_pr: bool,
    parent_commit: Option<String>,
    progress: Option<Progress>,
    /// `path_in_repo` -> `(oid, size)` of adds already uploaded via xet. When set, the preupload
    /// step is skipped and every other add is inlined.
    pre_uploaded_lfs: Option<&'a HashMap<String, (LargeFileOid, u64)>>,
    /// Retry policy for the commit request; the client's when `None`.
    retry_config: Option<RetryConfig>,
}

/// Internal options struct for [`HFRepository::upload_file`].
struct UploadFileParams {
    source: AddSource,
    path_in_repo: String,
    revision: Option<String>,
    commit_message: Option<String>,
    commit_description: Option<String>,
    create_pr: bool,
    parent_commit: Option<String>,
    progress: Option<Progress>,
}

/// Internal options struct for [`HFRepository::upload_folder`]'s multi-commit pipeline.
#[cfg(not(target_family = "wasm"))]
struct UploadOperationsParams {
    revision: Option<String>,
    commit_message: Option<String>,
    commit_description: Option<String>,
    create_pr: bool,
    parent_commit: Option<String>,
    delete_patterns: Option<Vec<String>>,
    /// Repository prefix (empty, or ending in `/`) that `delete_patterns` are matched relative to.
    delete_root: String,
    /// Content of the repository-root `.gitignore` being uploaded, when known before the stream starts.
    gitignore: Option<String>,
    progress: Option<Progress>,
}

/// Internal options struct for [`HFRepository::delete_file`].
struct DeleteFileParams {
    path_in_repo: String,
    revision: Option<String>,
    commit_message: Option<String>,
    create_pr: bool,
}

/// Internal options struct for [`HFRepository::delete_folder`].
struct DeleteFolderParams {
    path_in_repo: String,
    revision: Option<String>,
    commit_message: Option<String>,
    create_pr: bool,
}

impl<T: RepoType> HFRepository<T> {
    async fn create_commit_impl(&self, params: CreateCommitParams<'_>) -> HFResult<CommitInfo> {
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);
        let url = format!(
            "{}/commit/{}",
            self.hf_client.api_url(self.repo_type.plural(), &self.repo_path()),
            encode_ref(revision)
        );

        if params.progress.is_some() {
            let mut add_ops_count = 0;
            let mut total_bytes = 0u64;
            for op in params.operations.iter() {
                if let CommitOperation::Add { source, .. } = op {
                    add_ops_count += 1;
                    total_bytes += match source {
                        AddSource::Bytes(b) => b.len() as u64,
                        AddSource::Stream(s) => s.size(),
                        #[cfg(not(target_family = "wasm"))]
                        AddSource::File(p) => std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
                    };
                }
            }
            params.progress.emit(UploadEvent::Start {
                total_files: add_ops_count,
                total_bytes,
            });
        }

        // Determine which files should be uploaded via xet vs. inline (regular). Files uploaded via
        // xet are referenced in the commit NDJSON by their sha256 (LFS mode) or Xet hash (Xet mode).
        let preuploaded;
        let lfs_uploaded: &HashMap<String, (LargeFileOid, u64)> = match params.pre_uploaded_lfs {
            Some(pre_uploaded) => pre_uploaded,
            None => {
                preuploaded = self.preupload_and_upload_lfs_files(&params, revision).await?;
                &preuploaded
            },
        };

        let mut body: Vec<u8> = Vec::new();

        let mut header_value = serde_json::json!({
            "summary": params.commit_message,
            "description": params.commit_description.as_deref().unwrap_or(""),
        });
        if let Some(ref parent) = params.parent_commit {
            header_value["parentCommit"] = serde_json::Value::String(parent.clone());
        }
        write_ndjson_line(&mut body, &serde_json::json!({"key": "header", "value": header_value}))?;

        for op in params.operations.iter() {
            match op {
                CommitOperation::Add { path_in_repo, source } => {
                    if let Some((oid, size)) = lfs_uploaded.get(path_in_repo) {
                        tracing::info!(
                            path = path_in_repo.as_str(),
                            algo = oid.algo(),
                            oid = oid.as_str(),
                            size,
                            "adding lfsFile entry to commit"
                        );
                        write_ndjson_line(&mut body, &lfs_file_entry(path_in_repo, oid, *size))?;
                    } else {
                        tracing::info!(path = path_in_repo.as_str(), "adding inline base64 file entry to commit");
                        write_inline_entry(&mut body, path_in_repo, source).await?;
                    }
                },
                CommitOperation::Delete { path_in_repo } => {
                    write_ndjson_line(
                        &mut body,
                        &serde_json::json!({
                            "key": "deletedFile",
                            "value": {"path": path_in_repo}
                        }),
                    )?;
                },
            }
        }
        let body = bytes::Bytes::from(body);

        params.progress.emit(UploadEvent::Committing);

        let mut headers = self.hf_client.auth_headers();
        headers.insert(reqwest::header::CONTENT_TYPE, "application/x-ndjson".parse().unwrap());

        let create_pr = params.create_pr;
        let retry_config = params.retry_config.as_ref().unwrap_or(self.hf_client.retry_config());
        let response = retry::retry(retry_config, || {
            let mut req = self
                .hf_client
                .http_client()
                .post(&url)
                .headers(headers.clone())
                .body(body.clone());
            if create_pr {
                req = req.query(&[("create_pr", "1")]);
            }
            req.send()
        })
        .await?;
        let repo_path = self.repo_path();
        let response = self
            .hf_client
            .check_response(response, Some(&repo_path), crate::error::NotFoundContext::Repo)
            .await?;

        params.progress.emit(UploadEvent::Complete);
        Ok(response.json().await?)
    }

    async fn upload_file_impl(&self, params: UploadFileParams) -> HFResult<CommitInfo> {
        let commit_message = params
            .commit_message
            .clone()
            .unwrap_or_else(|| format!("Upload {}", params.path_in_repo));

        self.create_commit_impl(CreateCommitParams {
            operations: &[CommitOperation::Add {
                path_in_repo: params.path_in_repo.clone(),
                source: params.source.clone(),
            }],
            commit_message,
            commit_description: params.commit_description.clone(),
            revision: params.revision.clone(),
            create_pr: params.create_pr,
            parent_commit: params.parent_commit.clone(),
            progress: params.progress.clone(),
            pre_uploaded_lfs: None,
            retry_config: None,
        })
        .await
    }

    async fn delete_file_impl(&self, params: DeleteFileParams) -> HFResult<CommitInfo> {
        let commit_message = params
            .commit_message
            .clone()
            .unwrap_or_else(|| format!("Delete {}", params.path_in_repo));

        self.create_commit_impl(CreateCommitParams {
            operations: &[CommitOperation::delete(params.path_in_repo.clone())],
            commit_message,
            commit_description: None,
            revision: params.revision.clone(),
            create_pr: params.create_pr,
            parent_commit: None,
            progress: None,
            pre_uploaded_lfs: None,
            retry_config: None,
        })
        .await
    }

    async fn delete_folder_impl(&self, params: DeleteFolderParams) -> HFResult<CommitInfo> {
        let revision = params.revision.as_deref().unwrap_or(constants::DEFAULT_REVISION);

        let stream = self.list_tree().revision(revision.to_string()).recursive(true).send()?;
        futures::pin_mut!(stream);

        let mut operations = Vec::new();
        let prefix = if params.path_in_repo.ends_with('/') {
            params.path_in_repo.clone()
        } else {
            format!("{}/", params.path_in_repo)
        };

        while let Some(entry) = stream.next().await {
            let entry = entry?;
            if let RepoTreeEntry::File { path, .. } = entry
                && (path.starts_with(&prefix) || path == params.path_in_repo)
            {
                operations.push(CommitOperation::delete(path));
            }
        }

        let commit_message = params
            .commit_message
            .clone()
            .unwrap_or_else(|| format!("Delete {}", params.path_in_repo));

        self.create_commit_impl(CreateCommitParams {
            operations: &operations,
            commit_message,
            commit_description: None,
            revision: Some(revision.to_string()),
            create_pr: params.create_pr,
            parent_commit: None,
            progress: None,
            pre_uploaded_lfs: None,
            retry_config: None,
        })
        .await
    }

    /// Check upload modes for all files and upload LFS files via xet.
    ///
    /// Always calls the preupload endpoint to determine upload mode per file.
    ///
    /// Returns a map of path_in_repo -> (oid, size) for files that were
    /// uploaded via xet and should be referenced as lfsFile in the commit.
    async fn preupload_and_upload_lfs_files(
        &self,
        params: &CreateCommitParams<'_>,
        revision: &str,
    ) -> HFResult<HashMap<String, (LargeFileOid, u64)>> {
        let add_ops: Vec<(&String, &AddSource)> = params
            .operations
            .iter()
            .filter_map(|op| match op {
                CommitOperation::Add { path_in_repo, source } => Some((path_in_repo, source)),
                _ => None,
            })
            .collect();

        if add_ops.is_empty() {
            return Ok(HashMap::new());
        }

        // Step 1: Gather file info (path, size, sample, sha) for preupload check.
        // Sample + SHA are computed in a single source-read pass — see prepare_source.
        let mut file_infos: Vec<(String, u64, Vec<u8>, String, &AddSource)> = Vec::new();
        for (path_in_repo, source) in &add_ops {
            let (size, sample, sha256_oid) = prepare_source(source).await?;
            file_infos.push(((*path_in_repo).clone(), size, sample, sha256_oid, source));
        }

        let gitignore = uploaded_gitignore(add_ops.iter().map(|(path, source)| (path.as_str(), *source))).await?;

        // Step 2: Call preupload endpoint to classify files as "regular", "lfs" or "xet"
        tracing::info!("calling preupload endpoint to classify {} files", file_infos.len());
        let preupload_files = self
            .fetch_upload_modes(
                &self.repo_path(),
                self.repo_type.plural(),
                revision,
                &file_infos
                    .iter()
                    .map(|(path, size, sample, _, _)| (path.as_str(), *size, sample.as_slice()))
                    .collect::<Vec<_>>(),
                gitignore.as_deref(),
                params.create_pr,
            )
            .await?;
        tracing::info!(?preupload_files, "preupload classification complete");
        let upload_modes: HashMap<&str, UploadMode> = preupload_files
            .iter()
            .map(|file| (file.path.as_str(), file.upload_mode))
            .collect();

        // Step 3: Split large files by upload mode (empty files are always regular)
        let mut lfs_files: Vec<&(String, u64, Vec<u8>, String, &AddSource)> = Vec::new();
        let mut xet_files: Vec<&(String, u64, Vec<u8>, String, &AddSource)> = Vec::new();
        for file_info in &file_infos {
            let (path, size, _, _, _) = file_info;
            match upload_modes.get(path.as_str()) {
                Some(UploadMode::Lfs) if *size > 0 => lfs_files.push(file_info),
                Some(UploadMode::Xet) if *size > 0 => xet_files.push(file_info),
                _ => {},
            }
        }

        let mut uploaded = HashMap::new();
        if !xet_files.is_empty() {
            tracing::info!(
                xet_file_count = xet_files.len(),
                xet_files = ?xet_files.iter().map(|(p, s, _, _, _)| (p.as_str(), *s)).collect::<Vec<_>>(),
                "files requiring Xet upload"
            );
            uploaded.extend(self.upload_xet_mode_files(params, revision, &xet_files).await?);
        }
        if !lfs_files.is_empty() {
            tracing::info!(
                lfs_file_count = lfs_files.len(),
                lfs_files = ?lfs_files.iter().map(|(p, s, _, _, _)| (p.as_str(), *s)).collect::<Vec<_>>(),
                "files requiring LFS upload"
            );
            uploaded.extend(self.upload_lfs_files_via_xet(params, revision, &lfs_files).await?);
        }
        Ok(uploaded)
    }

    /// Upload files the Hub classified as "xet" (Xet V2 repos): no LFS batch negotiation and no sha256,
    /// the commit references each file by the Xet hash xet returns.
    async fn upload_xet_mode_files(
        &self,
        params: &CreateCommitParams<'_>,
        revision: &str,
        xet_mode_files: &[&(String, u64, Vec<u8>, String, &AddSource)],
    ) -> HFResult<HashMap<String, (LargeFileOid, u64)>> {
        let files: Vec<(String, AddSource)> = xet_mode_files
            .iter()
            .map(|(path, _, _, _, source)| (path.clone(), (*source).clone()))
            .collect();
        let infos = self
            .xet_upload(&files, revision, params.create_pr, Sha256Policy::Skip, &params.progress)
            .await?;
        if infos.len() != xet_mode_files.len() {
            return Err(HFError::Other(format!(
                "xet returned {} upload results for {} files",
                infos.len(),
                xet_mode_files.len()
            )));
        }
        Ok(xet_mode_files
            .iter()
            .zip(infos)
            .map(|((path, size, _, _, _), info)| (path.clone(), (LargeFileOid::Xet(info.hash), *size)))
            .collect())
    }

    /// Call the Hub preupload endpoint to classify each file: its upload mode ("lfs" or
    /// "regular"), its current remote oid, and whether the Hub would ignore it.
    async fn fetch_upload_modes(
        &self,
        repo_id: &str,
        api_segment: &str,
        revision: &str,
        files: &[(&str, u64, &[u8])],
        gitignore: Option<&str>,
        create_pr: bool,
    ) -> HFResult<Vec<PreuploadFileInfo>> {
        let url = format!("{}/preupload/{}", self.hf_client.api_url(api_segment, repo_id), encode_ref(revision));

        let files_payload: Vec<serde_json::Value> = files
            .iter()
            .map(|(path, size, sample)| {
                serde_json::json!({
                    "path": path,
                    "size": size,
                    "sample": base64::engine::general_purpose::STANDARD.encode(sample),
                })
            })
            .collect();

        let mut body = serde_json::json!({ "files": files_payload, "supportsXetUploadMode": true });
        if let Some(gitignore) = gitignore {
            body["gitIgnore"] = serde_json::Value::from(gitignore);
        }

        let headers = self.hf_client.auth_headers();
        let response = retry::retry(self.hf_client.retry_config(), || {
            let mut req = self.hf_client.http_client().post(&url).headers(headers.clone()).json(&body);
            if create_pr {
                req = req.query(&[("create_pr", "1")]);
            }
            req.send()
        })
        .await?;

        let response = self
            .hf_client
            .check_response(response, Some(repo_id), crate::error::NotFoundContext::Repo)
            .await?;

        let preupload: PreuploadResponse = response.json().await?;
        Ok(preupload.files)
    }

    /// Compute SHA256, negotiate LFS batch transfer, and upload via xet.
    async fn upload_lfs_files_via_xet(
        &self,
        params: &CreateCommitParams<'_>,
        revision: &str,
        lfs_files: &[&(String, u64, Vec<u8>, String, &AddSource)],
    ) -> HFResult<HashMap<String, (LargeFileOid, u64)>> {
        // Step 4: SHA-256 was already computed alongside the preupload sample in
        // `prepare_source` — see the per-file `file_infos` tuple. We just
        // unpack it here instead of re-reading each source.
        tracing::info!("collecting pre-computed SHA256 for {} LFS files", lfs_files.len());
        let lfs_with_sha: Vec<(String, u64, String, &AddSource)> = lfs_files
            .iter()
            .map(|(path, size, _, sha256_oid, source)| {
                tracing::info!(path = path.as_str(), size = *size, oid = sha256_oid.as_str(), "SHA256 reused");
                ((*path).clone(), *size, sha256_oid.clone(), *source)
            })
            .collect();

        // Step 5: Call LFS batch endpoint to negotiate transfer method
        let objects: Vec<(&str, u64)> = lfs_with_sha.iter().map(|(_, size, oid, _)| (oid.as_str(), *size)).collect();

        let repo_path = self.repo_path();
        tracing::info!("calling LFS batch endpoint for transfer negotiation");
        // PR uploads omit the target branch ref because contributors may not have write access to it.
        let transfer_revision = if params.create_pr { None } else { Some(revision) };
        let chosen_transfer = self
            .post_lfs_batch_info(&repo_path, self.repo_type.url_prefix(), transfer_revision, &objects)
            .await?;
        tracing::info!(?chosen_transfer, "LFS batch transfer negotiation complete");

        // Step 6: If server chose xet, upload via xet
        if chosen_transfer.as_deref() != Some("xet") {
            tracing::warn!(
                ?chosen_transfer,
                "LFS batch did not choose xet transfer; LFS files will fall through to inline upload"
            );
            return Ok(HashMap::new());
        }

        let xet_files: Vec<(String, AddSource)> = lfs_with_sha
            .iter()
            .map(|(path, _, _, source)| (path.clone(), (*source).clone()))
            .collect();

        self.xet_upload(&xet_files, revision, params.create_pr, Sha256Policy::Compute, &params.progress)
            .await?;

        let result: HashMap<String, (LargeFileOid, u64)> = lfs_with_sha
            .into_iter()
            .map(|(path, size, oid, _)| (path, (LargeFileOid::Sha256(oid), size)))
            .collect();

        Ok(result)
    }

    /// Call the LFS batch endpoint to negotiate the transfer method.
    /// Returns the chosen transfer (e.g., "xet", "basic", "multipart").
    async fn post_lfs_batch_info(
        &self,
        repo_id: &str,
        url_prefix: &str,
        revision: Option<&str>,
        objects: &[(&str, u64)],
    ) -> HFResult<Option<String>> {
        let url = format!("{}/{}{}.git/info/lfs/objects/batch", self.hf_client.endpoint(), url_prefix, repo_id);

        let objects_payload: Vec<serde_json::Value> = objects
            .iter()
            .map(|(oid, size)| {
                serde_json::json!({
                    "oid": oid,
                    "size": size,
                })
            })
            .collect();

        let mut body = serde_json::json!({
            "operation": "upload",
            "transfers": ["basic", "multipart", "xet"],
            "objects": objects_payload,
            "hash_algo": "sha256",
        });
        if let Some(revision) = revision {
            body["ref"] = serde_json::json!({ "name": revision });
        }

        let mut headers = self.hf_client.auth_headers();
        headers.insert(reqwest::header::ACCEPT, "application/vnd.git-lfs+json".parse().unwrap());
        headers.insert(reqwest::header::CONTENT_TYPE, "application/vnd.git-lfs+json".parse().unwrap());

        let response = retry::retry(self.hf_client.retry_config(), || {
            self.hf_client
                .http_client()
                .post(&url)
                .headers(headers.clone())
                .json(&body)
                .send()
        })
        .await?;

        let response = self
            .hf_client
            .check_response(response, Some(repo_id), crate::error::NotFoundContext::Repo)
            .await?;

        let batch: LfsBatchResponse = response.json().await?;
        Ok(batch.transfer)
    }
}

// --- Preupload and LFS upload integration ---

/// How the Hub wants a file uploaded, as classified by the preupload endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum UploadMode {
    /// Inlined (base64) in the commit.
    Regular,
    /// Uploaded via xet and committed by sha256.
    Lfs,
    /// Xet V2 repos: uploaded via xet without sha256 and committed by Xet hash.
    Xet,
}

#[derive(Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PreuploadFileInfo {
    path: String,
    upload_mode: UploadMode,
    /// Current remote oid: the sha256 for LFS files, the git blob sha1 for regular files. Absent for new
    /// files and for Xet-mode files.
    #[serde(default)]
    oid: Option<String>,
    /// Current remote Xet hash of a Xet-mode file. Absent for new files.
    #[serde(default)]
    xet_hash: Option<String>,
    /// Whether the Hub ignores this path (e.g., `.gitignore` rules), in which case it is not committed.
    #[serde(default)]
    should_ignore: bool,
}

impl PreuploadFileInfo {
    /// The remote oid a local large file is compared to: its sha256, or its Xet hash in Xet mode.
    fn remote_large_file_oid(&self) -> Option<&str> {
        match self.upload_mode {
            UploadMode::Xet => self.xet_hash.as_deref(),
            UploadMode::Lfs | UploadMode::Regular => self.oid.as_deref(),
        }
    }
}

/// Oid of a large file whose content xet already holds, which decides the `lfsFile` entry's `algo`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LargeFileOid {
    Sha256(String),
    Xet(String),
}

impl LargeFileOid {
    fn algo(&self) -> &'static str {
        match self {
            LargeFileOid::Sha256(_) => "sha256",
            LargeFileOid::Xet(_) => "xet",
        }
    }

    fn as_str(&self) -> &str {
        match self {
            LargeFileOid::Sha256(oid) | LargeFileOid::Xet(oid) => oid,
        }
    }
}

fn lfs_file_entry(path_in_repo: &str, oid: &LargeFileOid, size: u64) -> serde_json::Value {
    serde_json::json!({
        "key": "lfsFile",
        "value": {
            "path": path_in_repo,
            "algo": oid.algo(),
            "oid": oid.as_str(),
            "size": size,
        }
    })
}

#[derive(Debug, serde::Deserialize)]
struct PreuploadResponse {
    files: Vec<PreuploadFileInfo>,
}

#[derive(Debug, serde::Deserialize)]
struct LfsBatchResponse {
    transfer: Option<String>,
}

async fn read_source_bytes(source: &AddSource) -> HFResult<bytes::Bytes> {
    Ok(match source {
        #[cfg(not(target_family = "wasm"))]
        AddSource::File(path) => {
            bytes::Bytes::from(blocking_file_io(path, "file read", |path| std::fs::read(path)).await?)
        },
        AddSource::Bytes(bytes) => bytes.clone(),
        AddSource::Stream(s) => {
            let mut stream = s.open();
            let mut buf = bytes::BytesMut::with_capacity(s.size() as usize);
            while let Some(chunk) = stream.next().await {
                buf.extend_from_slice(&chunk?);
            }
            buf.freeze()
        },
    })
}

/// Content of the repository-root `.gitignore` among `operations`, which the Hub applies to the
/// preupload's `shouldIgnore` checks in place of the hosted one.
/// Runs blocking file I/O on `path` off the async runtime; its I/O errors name the path.
#[cfg(not(target_family = "wasm"))]
async fn blocking_file_io<T: Send + 'static>(
    path: &std::path::Path,
    task: &str,
    io: impl FnOnce(&std::path::Path) -> std::io::Result<T> + Send + 'static,
) -> HFResult<T> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let result = io(&path);
        result.map_err(|source| HFError::LocalIo { path, source })
    })
    .await
    .map_err(|e| HFError::Other(format!("{task} task failed: {e}")))?
}

async fn uploaded_gitignore<'a>(
    mut operations: impl Iterator<Item = (&'a str, &'a AddSource)>,
) -> HFResult<Option<String>> {
    let Some((_, source)) = operations.find(|(path_in_repo, _)| *path_in_repo == ".gitignore") else {
        return Ok(None);
    };
    let content = read_source_bytes(source).await?;
    String::from_utf8(content.to_vec())
        .map(Some)
        .map_err(|_| HFError::InvalidParameter(".gitignore is not valid UTF-8".to_string()))
}

/// `folder_path/.gitignore`, read before the walk so every preupload carries it, as
/// `huggingface_hub` does.
#[cfg(not(target_family = "wasm"))]
async fn local_gitignore(folder_path: &std::path::Path) -> HFResult<Option<String>> {
    let path = folder_path.join(".gitignore");
    let is_file = blocking_file_io(&path, ".gitignore check", |path| {
        Ok(std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file()))
    })
    .await?;
    if !is_file {
        return Ok(None);
    }
    uploaded_gitignore(std::iter::once((".gitignore", &AddSource::file(path)))).await
}

fn write_ndjson_line(body: &mut Vec<u8>, line: &serde_json::Value) -> HFResult<()> {
    serde_json::to_writer(&mut *body, line)?;
    body.push(b'\n');
    Ok(())
}

/// Appends a base64 `file` entry, encoding the content straight into `body` (base64 output needs
/// no JSON escaping) instead of building an intermediate string and JSON value.
async fn write_inline_entry(body: &mut Vec<u8>, path_in_repo: &str, source: &AddSource) -> HFResult<()> {
    let content = read_source_bytes(source).await?;
    body.extend_from_slice(br#"{"key":"file","value":{"content":""#);
    let start = body.len();
    body.resize(start + base64::encoded_len(content.len(), true).unwrap_or_default(), 0);
    let written = base64::engine::general_purpose::STANDARD
        .encode_slice(&content, &mut body[start..])
        .map_err(|e| HFError::Other(format!("base64 encoding of {path_in_repo} failed: {e}")))?;
    body.truncate(start + written);
    body.extend_from_slice(br#"","path":"#);
    serde_json::to_writer(&mut *body, path_in_repo)?;
    body.extend_from_slice(br#","encoding":"base64"}}"#);
    body.push(b'\n');
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

const PREUPLOAD_SAMPLE_SIZE: usize = 512;

// Compute size, preupload sample, and SHA-256 in a single pass so a stream
// source is only read twice total: the metadata pass here and the xet upload.
async fn prepare_source(source: &AddSource) -> HFResult<(u64, Vec<u8>, String)> {
    match source {
        AddSource::Bytes(bytes) => {
            let sample = bytes[..std::cmp::min(bytes.len(), PREUPLOAD_SAMPLE_SIZE)].to_vec();
            let hash = Sha256::digest(bytes);
            Ok((bytes.len() as u64, sample, hex_encode(&hash)))
        },
        AddSource::Stream(s) => {
            let mut stream = s.open();
            let mut sample: Vec<u8> = Vec::with_capacity(PREUPLOAD_SAMPLE_SIZE);
            let mut hasher = Sha256::new();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                hasher.update(&chunk);
                if sample.len() < PREUPLOAD_SAMPLE_SIZE {
                    let take = std::cmp::min(PREUPLOAD_SAMPLE_SIZE - sample.len(), chunk.len());
                    sample.extend_from_slice(&chunk[..take]);
                }
            }
            Ok((s.size(), sample, hex_encode(&hasher.finalize())))
        },
        #[cfg(not(target_family = "wasm"))]
        AddSource::File(path) => {
            blocking_file_io(path, "prepare_source", |path| {
                let mut file = std::fs::File::open(path)?;
                let size = file.metadata()?.len();
                let mut hasher = Sha256::new();
                let mut sample: Vec<u8> = Vec::with_capacity(PREUPLOAD_SAMPLE_SIZE);
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let n = file.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    if sample.len() < PREUPLOAD_SAMPLE_SIZE {
                        let take = std::cmp::min(PREUPLOAD_SAMPLE_SIZE - sample.len(), n);
                        sample.extend_from_slice(&buf[..take]);
                    }
                }
                Ok((size, sample, hex_encode(&hasher.finalize())))
            })
            .await
        },
    }
}

/// Size and preupload sample of a source, reading only its first [`PREUPLOAD_SAMPLE_SIZE`] bytes.
#[cfg(not(target_family = "wasm"))]
async fn prepare_sample(source: &AddSource) -> HFResult<(u64, Vec<u8>)> {
    match source {
        AddSource::Bytes(bytes) => Ok((bytes.len() as u64, bytes[..bytes.len().min(PREUPLOAD_SAMPLE_SIZE)].to_vec())),
        AddSource::Stream(s) => {
            let mut stream = s.open();
            let mut sample = Vec::with_capacity(PREUPLOAD_SAMPLE_SIZE);
            while sample.len() < PREUPLOAD_SAMPLE_SIZE {
                let Some(chunk) = stream.next().await else {
                    break;
                };
                let chunk = chunk?;
                let take = (PREUPLOAD_SAMPLE_SIZE - sample.len()).min(chunk.len());
                sample.extend_from_slice(&chunk[..take]);
            }
            Ok((s.size(), sample))
        },
        AddSource::File(path) => {
            blocking_file_io(path, "preupload sample", |path| {
                let file = std::fs::File::open(path)?;
                let size = file.metadata()?.len();
                let mut sample = Vec::with_capacity(PREUPLOAD_SAMPLE_SIZE);
                file.take(PREUPLOAD_SAMPLE_SIZE as u64).read_to_end(&mut sample)?;
                Ok((size, sample))
            })
            .await
        },
    }
}

/// Git blob SHA-1 of a source (`sha1("blob {size}\0" + content)`), the oid the Hub reports for regular files.
#[cfg(not(target_family = "wasm"))]
async fn git_blob_sha1(source: &AddSource, size: u64) -> HFResult<String> {
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {size}\0").as_bytes());
    match source {
        AddSource::Bytes(bytes) => hasher.update(bytes),
        AddSource::Stream(s) => {
            let mut stream = s.open();
            while let Some(chunk) = stream.next().await {
                hasher.update(&chunk?);
            }
        },
        AddSource::File(path) => {
            hasher = blocking_file_io(path, "git blob hash", move |path| {
                let mut file = std::fs::File::open(path)?;
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let n = file.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                }
                Ok(hasher)
            })
            .await?;
        },
    }
    Ok(hex_encode(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    #[tokio::test]
    async fn inline_entry_round_trips() {
        let mut body = b"header\n".to_vec();
        super::write_inline_entry(&mut body, "a.txt", &super::AddSource::bytes(b"hello".as_slice()))
            .await
            .unwrap();
        let line = body.strip_prefix(b"header\n".as_slice()).unwrap();
        assert_eq!(line.last(), Some(&b'\n'));
        assert_eq!(line.iter().filter(|&&byte| byte == b'\n').count(), 1);
        let entry: serde_json::Value = serde_json::from_slice(line).unwrap();
        assert_eq!(
            entry,
            serde_json::json!({
                "key": "file",
                "value": {"content": "aGVsbG8=", "path": "a.txt", "encoding": "base64"},
            })
        );
    }

    #[tokio::test]
    async fn git_blob_sha1_matches_git_hash_object() {
        for (content, expected) in [
            (b"x".as_slice(), "c1b0730e0133447badcfd47fd144e254807b06e1"),
            (b"".as_slice(), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
        ] {
            let source = super::AddSource::bytes(content);
            assert_eq!(super::git_blob_sha1(&source, content.len() as u64).await.unwrap(), expected);
        }
    }

    #[tokio::test]
    async fn missing_file_errors_name_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.txt");
        let source = super::AddSource::file(missing.clone());
        let names_missing =
            |err: super::HFError| matches!(&err, super::HFError::LocalIo { path, .. } if path == &missing);
        assert!(names_missing(super::read_source_bytes(&source).await.unwrap_err()));
        assert!(names_missing(super::prepare_source(&source).await.unwrap_err()));
        assert!(names_missing(super::prepare_sample(&source).await.unwrap_err()));
        assert!(names_missing(super::git_blob_sha1(&source, 0).await.unwrap_err()));
    }

    #[test]
    fn preupload_xet_mode_reports_the_remote_xet_hash() {
        let response: super::PreuploadResponse = serde_json::from_str(
            r#"{"files":[
                {"path":"new.bin","uploadMode":"xet","shouldIgnore":false},
                {"path":"same.bin","uploadMode":"xet","xetHash":"abc","shouldIgnore":false},
                {"path":"v1.bin","uploadMode":"lfs","oid":"sha","shouldIgnore":false},
                {"path":"a.txt","uploadMode":"regular","oid":"sha1","shouldIgnore":false}
            ]}"#,
        )
        .unwrap();
        let modes: Vec<(super::UploadMode, Option<&str>)> = response
            .files
            .iter()
            .map(|file| (file.upload_mode, file.remote_large_file_oid()))
            .collect();
        assert_eq!(
            modes,
            [
                (super::UploadMode::Xet, None),
                (super::UploadMode::Xet, Some("abc")),
                (super::UploadMode::Lfs, Some("sha")),
                (super::UploadMode::Regular, Some("sha1")),
            ]
        );
    }

    #[test]
    fn lfs_file_entry_carries_the_oid_algo() {
        let xet = super::lfs_file_entry("model.bin", &super::LargeFileOid::Xet("abc".to_string()), 7);
        assert_eq!(
            xet,
            serde_json::json!({"key":"lfsFile","value":{"path":"model.bin","algo":"xet","oid":"abc","size":7}})
        );
        let sha256 = super::lfs_file_entry("model.bin", &super::LargeFileOid::Sha256("def".to_string()), 7);
        assert_eq!(sha256["value"]["algo"], "sha256");
        assert_eq!(sha256["value"]["oid"], "def");
    }

    #[tokio::test]
    async fn create_pr_calls_preupload_url() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request_line = String::new();
            socket.read_line(&mut request_line).await.unwrap();
            socket
                .get_mut()
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n{\"files\":[]}")
                .await
                .unwrap();
            request_line
        });

        crate::HFClient::builder()
            .endpoint(endpoint)
            .build()
            .unwrap()
            .model("owner", "repo")
            .fetch_upload_modes("owner/repo", "models", "main", &[], None, true)
            .await
            .unwrap();

        let request_line = server.await.unwrap();
        assert_eq!(request_line, "POST /api/models/owner/repo/preupload/main?create_pr=1 HTTP/1.1\r\n");
    }
}

#[bon]
impl<T: RepoType> HFRepository<T> {
    /// Create a commit with multiple operations.
    ///
    /// This is the lowest-level public mutation API in the files' module. Use it when you need an
    /// explicit mix of add and delete operations in one commit. For one-shot workflows, prefer
    /// [`HFRepository::upload_file`], [`HFRepository::upload_folder`],
    /// [`HFRepository::delete_file`], or [`HFRepository::delete_folder`].
    ///
    /// Endpoint: `POST /api/{repo_type}s/{repo_id}/commit/{revision}`.
    ///
    /// # Parameters
    ///
    /// - `operations` (required): list of file operations to include in the commit.
    /// - `commit_message` (required): commit message.
    /// - `commit_description`: extended description for the commit.
    /// - `revision`: branch to commit to. Defaults to the main branch.
    /// - `create_pr` (default `false`): create a pull request instead of committing directly.
    /// - `parent_commit`: expected parent commit SHA. Fails if the branch head moved past it.
    /// - `progress`: optional progress handler.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn create_commit(
        &self,
        /// List of file operations to include in the commit.
        operations: Vec<CommitOperation>,
        /// Commit message.
        #[builder(into)]
        commit_message: String,
        /// Extended description for the commit.
        #[builder(into)]
        commit_description: Option<String>,
        /// Branch to commit to. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Create a pull request instead of committing directly.
        #[builder(default)]
        create_pr: bool,
        /// Expected parent commit SHA. Fails if the branch head moved past it.
        #[builder(into)]
        parent_commit: Option<String>,
        /// Progress handler.
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        Box::pin(self.create_commit_impl(CreateCommitParams {
            operations: &operations,
            commit_message,
            commit_description,
            revision,
            create_pr,
            parent_commit,
            progress,
            pre_uploaded_lfs: None,
            retry_config: None,
        }))
        .await
    }

    /// Upload a single file to a repository.
    ///
    /// Convenience wrapper around [`HFRepository::create_commit`]. If `commit_message` is
    /// omitted, a default `"Upload {path}"` message is used.
    ///
    /// # Parameters
    ///
    /// - `source` (required): file content source (bytes or local file path).
    /// - `path_in_repo` (required): destination path within the repository.
    /// - `revision`: branch to upload to. Defaults to the main branch.
    /// - `commit_message`, `commit_description`, `create_pr`, `parent_commit`, `progress`: same as
    ///   [`HFRepository::create_commit`]. `create_pr` defaults to `false`.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn upload_file(
        &self,
        /// File content source.
        source: AddSource,
        /// Destination path within the repository.
        #[builder(into)]
        path_in_repo: String,
        /// Branch to upload to. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Commit message. Same as [`HFRepository::create_commit`].
        #[builder(into)]
        commit_message: Option<String>,
        /// Extended description for the commit. Same as [`HFRepository::create_commit`].
        #[builder(into)]
        commit_description: Option<String>,
        /// Create a pull request instead of committing directly. Same as [`HFRepository::create_commit`].
        #[builder(default)]
        create_pr: bool,
        /// Expected parent commit SHA. Same as [`HFRepository::create_commit`].
        #[builder(into)]
        parent_commit: Option<String>,
        /// Progress handler. Same as [`HFRepository::create_commit`].
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        Box::pin(self.upload_file_impl(UploadFileParams {
            source,
            path_in_repo,
            revision,
            commit_message,
            commit_description,
            create_pr,
            parent_commit,
            progress,
        }))
        .await
    }

    /// Upload a local folder to a repository.
    ///
    /// The folder is walked on the blocking thread pool in chunks pulled by a multi-commit pipeline, so uploading
    /// and committing start before the walk finishes. A small folder lands as a single commit; a large one is split
    /// across several sequential commits whose size adapts to how fast the Hub accepts them (mirroring
    /// `huggingface_hub`), with the next batches' LFS content uploading while the current one is committed. Each
    /// commit reports [`UploadEvent::CommitCompleted`], and the returned [`CommitInfo`] describes the last one.
    ///
    /// Later commits are titled `"{commit_message} (part N)"`. `parent_commit`, if set, only guards the
    /// first commit. Files whose content already matches the remote, or that the Hub reports as ignored,
    /// are skipped and reported through [`UploadEvent::FilesSkipped`]; a batch left empty makes no commit. When nothing
    /// is uploaded or deleted, no commit is made (and no pull request opened) and the returned [`CommitInfo`]
    /// describes the revision's current head.
    ///
    /// Deletes requested through `delete_patterns` are committed with the final batch (or alone, when
    /// nothing else changed), never with an earlier one; a long delete list is split over several final
    /// commits. They skip every path uploaded by this call and the root `.gitattributes`. If the upload
    /// fails before its final commit, nothing is deleted.
    /// **Breaking change:** `delete_patterns` used to be matched against repo-root paths and deleted in
    /// the first commit; they now follow `huggingface_hub` and only match files under `path_in_repo`.
    ///
    /// With `create_pr`, a pull request against the default branch is opened right before the first
    /// commit and every commit is pushed to its `refs/pr/N` ref; [`UploadEvent::PullRequestOpened`]
    /// reports it as soon as it exists and the returned [`CommitInfo`] carries `pr_url` and `pr_num`.
    /// Combining `create_pr` with a non-default `revision` fails with [`crate::HFError::InvalidParameter`].
    ///
    /// The upload is not atomic: if it fails midway, commits that already landed stay on the
    /// target ref and the original error is returned. Because the walk streams, this includes a local
    /// read error partway through the walk ([`crate::HFError::LocalIo`] naming the path): batches
    /// committed before it stay, but no deletes are made. Directories removed before the walk
    /// reads them are skipped. Re-running with the same arguments resumes
    /// cheaply: already-committed files are skipped as unchanged and previously uploaded xet data is
    /// deduplicated. When a pull request was opened, a warning logs how to resume into it: re-run
    /// with `revision = "refs/pr/N"` and without `create_pr` (re-running with `create_pr = true`
    /// opens a new pull request).
    ///
    /// All pattern arguments use [`globset`](https://docs.rs/globset) syntax (`*`, `?`, `**`,
    /// character classes, etc.), where `*` also matches `/` and a trailing `/` (e.g., `logs/`) matches
    /// everything below that directory. Backslashes in patterns are treated as path separators. Path
    /// strings are forward-slash-joined regardless of platform. An invalid pattern fails with
    /// [`crate::HFError::InvalidParameter`] before any request is made. Unlike `huggingface_hub`'s
    /// `fnmatch`, `**/x` also matches a root-level `x`, `{a,b}` is an alternation, `[^x]` is a
    /// negated class, and an unclosed `[` is an error rather than a literal.
    ///
    /// `.git` and `.cache/huggingface` folders are always skipped; any other file inside a `.git` or
    /// `.cache` folder fails the upload with [`crate::HFError::InvalidParameter`], as in
    /// `huggingface_hub`. Symlinks to files are uploaded with the target's content; symlinks to
    /// directories are not followed.
    ///
    /// # Parameters
    ///
    /// - `folder_path` (required): local folder path to upload. Must be a directory.
    /// - `path_in_repo`: destination directory within the repository (default: repo root). Leading and trailing `/` are
    ///   ignored.
    /// - `revision`: branch to upload to. Defaults to the main branch.
    /// - `commit_message`, `commit_description`: commit metadata.
    /// - `create_pr` (default `false`): open a pull request and commit every batch to it. Cannot be combined with a
    ///   non-default `revision`.
    /// - `parent_commit`: expected parent commit SHA, checked on the first commit only.
    /// - `allow_patterns`: globs selecting which local files to include. Matched against each discovered file's path
    ///   relative to `folder_path` (e.g., `data/train.bin`, not the absolute path and not prefixed with
    ///   `path_in_repo`). When set, only files matching at least one pattern are uploaded.
    /// - `ignore_patterns`: globs of local files to skip. Matched against the same `folder_path`-relative paths as
    ///   `allow_patterns`.
    /// - `delete_patterns`: globs of *remote* files to delete in the final commit(s). Only files under `path_in_repo`
    ///   are candidates, and each is matched by its path relative to `path_in_repo` — e.g., with `path_in_repo =
    ///   "checkpoints"`, `*.bin` removes every remote `.bin` file under `checkpoints/`.
    /// - `progress`: optional progress handler.
    #[cfg(not(target_family = "wasm"))]
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn upload_folder(
        &self,
        /// Local folder path to upload. Must be a directory.
        #[builder(into)]
        folder_path: PathBuf,
        /// Destination directory within the repository (default: repo root). Leading and trailing `/` are ignored.
        #[builder(into)]
        path_in_repo: Option<String>,
        /// Branch to upload to. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Commit message.
        #[builder(into)]
        commit_message: Option<String>,
        /// Extended description for the commit.
        #[builder(into)]
        commit_description: Option<String>,
        /// Create a pull request instead of committing directly.
        #[builder(default)]
        create_pr: bool,
        /// Expected parent commit SHA, checked on the first commit only.
        #[builder(into)]
        parent_commit: Option<String>,
        /// Globs selecting which local files to include. Matched against each discovered file's path
        /// relative to `folder_path` (e.g., `data/train.bin`, not the absolute path and not prefixed with
        /// `path_in_repo`). When set, only files matching at least one pattern are uploaded.
        allow_patterns: Option<Vec<String>>,
        /// Globs of local files to skip. Matched against the same `folder_path`-relative paths as
        /// `allow_patterns`.
        ignore_patterns: Option<Vec<String>>,
        /// Globs of *remote* files to delete in the final commit(s). Only files under `path_in_repo` are
        /// candidates, and each is matched by its path relative to `path_in_repo`.
        delete_patterns: Option<Vec<String>>,
        /// Progress handler.
        #[builder(into)]
        progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        let filter = walk::PathFilter::new(allow_patterns.as_deref(), ignore_patterns.as_deref())?;
        let repo_prefix = walk::repo_prefix(path_in_repo.as_deref());
        let gitignore = if repo_prefix.is_empty() && filter.is_included(".gitignore") {
            local_gitignore(&folder_path).await?
        } else {
            None
        };
        let walk_prefix = repo_prefix.clone();
        let walker = tokio::task::spawn_blocking(move || walk::FolderWalker::new(&folder_path, walk_prefix, filter))
            .await
            .map_err(|e| HFError::Other(format!("Folder walk task failed: {e}")))??;
        Box::pin(self.upload_operations_pipeline(
            Box::pin(walker.into_stream()),
            UploadOperationsParams {
                revision,
                commit_message: Some(commit_message.unwrap_or_else(|| "Upload folder".to_string())),
                commit_description,
                create_pr,
                parent_commit,
                delete_patterns,
                delete_root: repo_prefix,
                gitignore,
                progress,
            },
        ))
        .await
    }

    /// Delete a file from a repository.
    ///
    /// Convenience wrapper around [`HFRepository::create_commit`]. If `commit_message` is
    /// omitted, a default `"Delete {path}"` message is used.
    ///
    /// # Parameters
    ///
    /// - `path_in_repo` (required): path of the file to delete.
    /// - `revision`: branch to delete from. Defaults to the main branch.
    /// - `commit_message`: commit message.
    /// - `create_pr` (default `false`): create a pull request instead of committing directly.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn delete_file(
        &self,
        /// Path of the file to delete.
        #[builder(into)]
        path_in_repo: String,
        /// Branch to delete from. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Commit message.
        #[builder(into)]
        commit_message: Option<String>,
        /// Create a pull request instead of committing directly.
        #[builder(default)]
        create_pr: bool,
    ) -> HFResult<CommitInfo> {
        Box::pin(self.delete_file_impl(DeleteFileParams {
            path_in_repo,
            revision,
            commit_message,
            create_pr,
        }))
        .await
    }

    /// Delete all files under a repository path.
    ///
    /// The current tree is listed recursively and every file at or below `path_in_repo` is turned
    /// into a delete operation. Directories disappear as a consequence of deleting their contents.
    ///
    /// # Parameters
    ///
    /// - `path_in_repo` (required): folder path within the repository.
    /// - `revision`: branch to delete from. Defaults to the main branch.
    /// - `commit_message`: commit message.
    /// - `create_pr` (default `false`): create a pull request instead of committing directly.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub async fn delete_folder(
        &self,
        /// Folder path within the repository.
        #[builder(into)]
        path_in_repo: String,
        /// Branch to delete from. Defaults to the main branch.
        #[builder(into)]
        revision: Option<String>,
        /// Commit message.
        #[builder(into)]
        commit_message: Option<String>,
        /// Create a pull request instead of committing directly.
        #[builder(default)]
        create_pr: bool,
    ) -> HFResult<CommitInfo> {
        Box::pin(self.delete_folder_impl(DeleteFolderParams {
            path_in_repo,
            revision,
            commit_message,
            create_pr,
        }))
        .await
    }
}

#[cfg(all(feature = "blocking", not(target_family = "wasm")))]
#[bon]
impl<T: RepoType> crate::blocking::HFRepositorySync<T> {
    /// Blocking counterpart of [`HFRepository::create_commit`]. See the async method for
    /// parameters and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn create_commit(
        &self,
        operations: Vec<CommitOperation>,
        #[builder(into)] commit_message: String,
        #[builder(into)] commit_description: Option<String>,
        #[builder(into)] revision: Option<String>,
        #[builder(default)] create_pr: bool,
        #[builder(into)] parent_commit: Option<String>,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        self.runtime.block_on(
            self.inner
                .create_commit()
                .operations(operations)
                .commit_message(commit_message)
                .maybe_commit_description(commit_description)
                .maybe_revision(revision)
                .create_pr(create_pr)
                .maybe_parent_commit(parent_commit)
                .maybe_progress(progress)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::upload_file`]. See the async method for parameters
    /// and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn upload_file(
        &self,
        source: AddSource,
        #[builder(into)] path_in_repo: String,
        #[builder(into)] revision: Option<String>,
        #[builder(into)] commit_message: Option<String>,
        #[builder(into)] commit_description: Option<String>,
        #[builder(default)] create_pr: bool,
        #[builder(into)] parent_commit: Option<String>,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        self.runtime.block_on(
            self.inner
                .upload_file()
                .source(source)
                .path_in_repo(path_in_repo)
                .maybe_revision(revision)
                .maybe_commit_message(commit_message)
                .maybe_commit_description(commit_description)
                .create_pr(create_pr)
                .maybe_parent_commit(parent_commit)
                .maybe_progress(progress)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::upload_folder`]. See the async method for
    /// parameters and behavior.
    #[cfg(not(target_family = "wasm"))]
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn upload_folder(
        &self,
        #[builder(into)] folder_path: PathBuf,
        #[builder(into)] path_in_repo: Option<String>,
        #[builder(into)] revision: Option<String>,
        #[builder(into)] commit_message: Option<String>,
        #[builder(into)] commit_description: Option<String>,
        #[builder(default)] create_pr: bool,
        #[builder(into)] parent_commit: Option<String>,
        allow_patterns: Option<Vec<String>>,
        ignore_patterns: Option<Vec<String>>,
        delete_patterns: Option<Vec<String>>,
        #[builder(into)] progress: Option<Progress>,
    ) -> HFResult<CommitInfo> {
        self.runtime.block_on(
            self.inner
                .upload_folder()
                .folder_path(folder_path)
                .maybe_path_in_repo(path_in_repo)
                .maybe_revision(revision)
                .maybe_commit_message(commit_message)
                .maybe_commit_description(commit_description)
                .create_pr(create_pr)
                .maybe_parent_commit(parent_commit)
                .maybe_allow_patterns(allow_patterns)
                .maybe_ignore_patterns(ignore_patterns)
                .maybe_delete_patterns(delete_patterns)
                .maybe_progress(progress)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::delete_file`]. See the async method for parameters
    /// and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn delete_file(
        &self,
        #[builder(into)] path_in_repo: String,
        #[builder(into)] revision: Option<String>,
        #[builder(into)] commit_message: Option<String>,
        #[builder(default)] create_pr: bool,
    ) -> HFResult<CommitInfo> {
        self.runtime.block_on(
            self.inner
                .delete_file()
                .path_in_repo(path_in_repo)
                .maybe_revision(revision)
                .maybe_commit_message(commit_message)
                .create_pr(create_pr)
                .send(),
        )
    }

    /// Blocking counterpart of [`HFRepository::delete_folder`]. See the async method for
    /// parameters and behavior.
    #[builder(finish_fn = send, derive(Debug, Clone))]
    pub fn delete_folder(
        &self,
        #[builder(into)] path_in_repo: String,
        #[builder(into)] revision: Option<String>,
        #[builder(into)] commit_message: Option<String>,
        #[builder(default)] create_pr: bool,
    ) -> HFResult<CommitInfo> {
        self.runtime.block_on(
            self.inner
                .delete_folder()
                .path_in_repo(path_in_repo)
                .maybe_revision(revision)
                .maybe_commit_message(commit_message)
                .create_pr(create_pr)
                .send(),
        )
    }
}
