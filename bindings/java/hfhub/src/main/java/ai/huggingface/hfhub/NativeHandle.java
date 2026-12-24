// Hand-written base for every generated native-handle class in this package.
//
// The upstream generator emitted 145 flat `final class X implements AutoCloseable`
// classes, each duplicating the same `address` field / constructor / `wrap` /
// `close` boilerplate and (incorrectly) inheriting nothing, although the Rust
// types share a real hierarchy:
//   - every type is an owned native handle closed by its `nb_*_delete` C function;
//   - `HFRepository<T: RepoType>` / `HFRepositorySync<T: RepoType>` are generic over
//     the RepoType marker types (see HFRepository.java / HFRepositorySync.java);
//   - trait implementors (ProgressHandler, RepoType, ...) plug in via interfaces.
// This class centralises the handle plumbing so the hierarchy is visible in Java
// (`instanceof`, upcasts to HFRepository<RepoTypeModel>, ... work as in Rust).
package ai.huggingface.hfhub;

/** Base class for all NativeBridge-generated hf-hub native handles. */
public abstract class NativeHandle implements AutoCloseable {
    protected long address;

    protected NativeHandle(long address) {
        if (address == 0L) throw new NullPointerException("address");
        this.address = address;
    }

    public final long address() { return address; }

    /** Native delete hook (`nb_<type>_delete`), supplied by each subclass. */
    protected abstract void deleteNative(long address);

    @Override
    public void close() {
        if (address != 0L) {
            long a = address;
            address = 0L;
            deleteNative(a);
        }
    }
}
