import io.nativebridge.hfhub.HFClientSync;

/**
 * Native (transpiled Rust hf-hub 1.1.0 via nativebridge) smoke test:
 * loads libhfhub_jni.so from the hfhub-native jar and constructs the
 * blocking client + a model-repository handle. No network call is made.
 */
public class NativeBridgeSmokeExample {
    public static void main(String[] args) {
        try (HFClientSync client = HFClientSync.create()) {
            System.out.println("nativeClient address=0x" + Long.toHexString(client.address()));
            var repo = client.model("Qwen", "Qwen3-0.8B");
            System.out.println("nativeRepoHandle address=0x" + Long.toHexString(repo.address()));
        }
        System.out.println("NATIVE_BRIDGE_SMOKE_OK");
    }
}
