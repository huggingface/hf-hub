// Hand-written trait mapping (Rust `pub trait StreamFactory: Send + Sync` in
// hf-hub/src/repository/files.rs). In Rust only opaque stream sources expose
// `open()`; Java classes implement this interface only where the native object
// really is a re-openable stream factory (StreamSource wrapper below).
package ai.huggingface.hfhub;

/** Rust `trait StreamFactory { fn open(&self) -> SourceByteStream; }` */
public interface StreamFactory {
    long open();
}
