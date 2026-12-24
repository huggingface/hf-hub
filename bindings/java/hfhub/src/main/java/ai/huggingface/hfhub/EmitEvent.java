// Hand-written trait mapping (Rust `pub(crate) trait EmitEvent` in hf-hub/src/progress.rs).
// Unlike the generated classes, this interface is maintained by hand: in Rust it is
// blanket-implemented for every `T: ProgressHandler`, which the Java hierarchy models
// by having `ProgressHandler extends EmitEvent` (see ProgressHandler.java).
package ai.huggingface.hfhub;

/** Rust `trait EmitEvent { fn emit(&self, event: impl Into<ProgressEvent>); }` */
public interface EmitEvent {
    void emit(long event);
}
