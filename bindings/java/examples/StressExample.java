import org.bytedeco.pytorch.llm.hub.HfHub;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * Stress test: concurrent offline snapshot resolution + revision-ref reads
 * against one shared cache (exercises HfCache blob/ref layout under load).
 * Usage: StressExample [threads=16] [repos=200] [rounds=5]
 */
public class StressExample {
    public static void main(String[] args) throws Exception {
        int threads = args.length > 0 ? Integer.parseInt(args[0]) : 16;
        int repos = args.length > 1 ? Integer.parseInt(args[1]) : 200;
        int rounds = args.length > 2 ? Integer.parseInt(args[2]) : 5;
        Path cacheDir = Files.createTempDirectory("hfhub-stress-cache");
        HfHub hub = HfHub.builder().cacheDir(cacheDir).offline(true).build();

        long tSeed = System.nanoTime();
        for (int i = 0; i < repos; i++) {
            hub.seedLocal("models", "stress/model-" + i, "main",
                    Map.of("config.json", "{\"i\":" + i + "}", "README.md", "# model " + i, "model.safetensors", "dummy-weights-" + i));
        }
        long seedMs = (System.nanoTime() - tSeed) / 1_000_000;
        System.out.printf("seeded repos=%d in %d ms (%.1f repos/s)%n", repos, seedMs, repos * 1000.0 / Math.max(1, seedMs));

        ExecutorService pool = Executors.newFixedThreadPool(threads);
        long totalOps = 0;
        long t0 = System.nanoTime();
        try {
            for (int round = 0; round < rounds; round++) {
                List<Future<?>> futures = new ArrayList<>();
                for (int i = 0; i < repos; i++) {
                    final int idx = i;
                    futures.add(pool.submit(() -> {
                        Path snap = hub.snapshotDownload("stress/model-" + idx, "main");
                        if (!Files.exists(snap.resolve("config.json")))
                            throw new IllegalStateException("missing config in " + snap);
                        if (hub.cache().resolveRevision("models", "stress/model-" + idx, "main") == null)
                            throw new IllegalStateException("unresolved revision for model-" + idx);
                        return null;
                    }));
                }
                for (Future<?> fu : futures) fu.get(); // propagate failures
                totalOps += repos;
            }
        } finally {
            pool.shutdownNow();
        }
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000;
        System.out.printf("STRESS_OK threads=%d repos=%d rounds=%d ops=%d elapsed=%d ms throughput=%.1f ops/s cache=%s%n",
                threads, repos, rounds, totalOps, elapsedMs, totalOps * 1000.0 / Math.max(1, elapsedMs), cacheDir);
    }
}
