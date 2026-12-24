// Hand-written generic base for the async `HFRepository<T: RepoType>` handles.
//
// In Rust there is ONE generic struct `HFRepository<T>` (hf-hub/src/repository/mod.rs)
// instantiated per RepoType marker. The generator flattened those instantiations
// into HFRepositoryRepoType{Any,Dataset,Kernel,Model,Space}; this class restores
// the generic supertype so the five marker classes form a real hierarchy:
//   HFRepositoryRepoTypeModel extends HFRepository<RepoTypeModel>, etc.
// Only members present (with identical names) on ALL five generated classes are
// hoisted here; kind-specific members (info(), runtime(), ...) stay on subclasses.
package ai.huggingface.hfhub;

/** Rust `pub struct HFRepository<T: RepoType>` (async client repository handle). */
public abstract class HFRepository<T extends RepoType> extends NativeHandle {
    protected HFRepository(long address) { super(address); }

    public abstract String owner();
    public abstract String name();
    public abstract String repoPath();
    public abstract T repoType();
    public abstract boolean exists();
    public abstract boolean revisionExists(String revision);
    public abstract boolean fileExists(String filename, String revision);
}
