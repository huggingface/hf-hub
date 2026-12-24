import org.bytedeco.pytorch.llm.hub.HfHub;
import java.nio.file.*;
import java.util.Map;

/** Production example: offline cache seeding + snapshot resolution (no network). */
public class OfflineSnapshotExample {
    public static void main(String[] args) throws Exception {
        Path cacheDir = args.length > 0 ? Path.of(args[0]) : Files.createTempDirectory("hfhub-example-cache");
        HfHub hub = HfHub.builder().cacheDir(cacheDir).offline(true).build();

        hub.seedLocal("models", "acme/tiny-gpt2", "main", Map.of(
                "config.json", "{\"architectures\":[\"GPT2LMHeadModel\"],\"vocab_size\":50257}",
                "README.md", "---\nlicense: apache-2.0\nlibrary_name: transformers\n---\n# tiny-gpt2\n", "model.safetensors", "dummy-weights"));

        Path snapshot = hub.snapshotDownload("acme/tiny-gpt2", "main");
        System.out.println("snapshot=" + snapshot);
        System.out.println("config exists=" + Files.exists(snapshot.resolve("config.json")));
        System.out.println("modelCard license=" + hub.readModelCard("acme/tiny-gpt2").license());
        System.out.println("diskUsage=" + hub.cache().diskUsage("models", "acme/tiny-gpt2"));
        System.out.println("OFFLINE_SNAPSHOT_OK cache=" + cacheDir);
    }
}
