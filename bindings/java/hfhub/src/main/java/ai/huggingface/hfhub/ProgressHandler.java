// Hand-written trait mapping (Rust `pub trait ProgressHandler` in hf-hub/src/progress.rs).
// Rust blanket-implements `EmitEvent` for every `ProgressHandler`, so this interface
// extends EmitEvent: every ProgressHandler is an EmitEvent, as in Rust.
package ai.huggingface.hfhub;

/** Rust `trait ProgressHandler: Send + Sync { fn on_progress(&self, event: &ProgressEvent); }` */
public interface ProgressHandler extends EmitEvent {
    void onProgress(long event);

    /** Blanket impl in Rust: `impl<T: ProgressHandler> EmitEvent for T` forwards to `on_progress`. */
    @Override default void emit(long event) { onProgress(event); }
}
