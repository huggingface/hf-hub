// Hand-written generic base for the blocking `HFRepositorySync<T: RepoType>` handles
// (hf-hub/src/blocking.rs: `pub struct HFRepositorySync<T: RepoType> { inner: Arc<HFRepository<T>> }`).
// The generator flattened the instantiations into HFRepositorySyncRepoType{...};
// this class restores the generic supertype, plus the `Clone` impl that Rust
// provides for HFRepositorySync<T> (each subclass keeps its covariant clone()).
package ai.huggingface.hfhub;

/** Rust `pub struct HFRepositorySync<T: RepoType>` (blocking repository handle). */
public abstract class HFRepositorySync<T extends RepoType> extends NativeHandle implements Cloneable {
    protected HFRepositorySync(long address) { super(address); }

    public abstract String owner();
    public abstract String name();
    public abstract String repoPath();
    public abstract T repoType();
    public abstract boolean exists();
    public abstract boolean revisionExists(String revision);
    public abstract boolean fileExists(String filename, String revision);
    @Override public abstract HFRepositorySync<T> clone();
}
