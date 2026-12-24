// Hand-written trait mapping (Rust sealed `pub trait RepoType` in
// hf-hub/src/repository/repo_type.rs). Sealed in Rust (only RepoTypeModel,
// RepoTypeDataset, RepoTypeSpace, RepoTypeKernel and RepoTypeAny implement it);
// in Java the closed set is expressed by the five implements-clauses plus this doc.
package ai.huggingface.hfhub;

/** Rust sealed trait `RepoType { singular(), plural(), url_prefix() }`. */
public interface RepoType {
    String singular();
    String plural();
    String urlPrefix();
}
