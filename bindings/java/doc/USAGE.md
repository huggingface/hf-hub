# hf-hub Java bindings (1.1.0)

Java bindings for the Rust `hf-hub` crate **1.1.0** (fork `main`), Maven
coordinates (two jars, mirroring the packaged structure):

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>hfhub</artifactId>
  <version>1.1.0-1.5.14</version>
</dependency>
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>hfhub-native</artifactId>
  <version>1.1.0-1.5.14</version>
  <classifier>linux-x86_64</classifier>
</dependency>
```

| Artifact | Contents |
|---|---|
| `org.bytedeco:hfhub` (glue) | `ai.huggingface.hfhub.*` (~140 generated JNI classes: `HFClientSync`, `HFRepositorySync*`, cache/bucket/Xet/upload types, `Hfhub_jniNative`), `org.bytedeco.pytorch.llm.hub.*` (`HfHub`, `HfCache`, `HfToken`, `HfTransfer`, `SafetensorsFormat050`) |
| `org.bytedeco:hfhub-native` (native) | `libhfhub_jni.so` at jar root (extracted to a temp file by `Hfhub_jniNative.load()`), packaged additionally with the `linux-x86_64` classifier |

`native/` holds the sources the `.so` was built from: `native/shim/src/lib.rs`
+ `native/shim/Cargo.toml` (Rust C-ABI shim over `../../../../hf-hub`),
`native/include/hfhub.h`, `native/jni/hfhub_jni.cpp`, and the raw cdylib
`native/libhf_hub_bridge.so` for non-Java linkers.

## Native (transpiled Rust) usage

```java
import ai.huggingface.hfhub.HFClientSync;

try (HFClientSync client = HFClientSync.create()) {
    var repo = client.model("Qwen", "Qwen3-0.8B");   // HFRepositorySync<RepoTypeModel>
    var ds   = client.dataset("acme", "my-dataset");
    var info = client.scanCache();                  // HFCacheInfo
}
```

### Class hierarchy (mirrors the Rust types)

All generated handle classes (PascalCase, in `ai.huggingface.hfhub`) share one
abstract base — previously the generator emitted 145 flat `final` classes with
duplicated `address`/`close` boilerplate and no visible relationship:

```
NativeHandle (abstract, AutoCloseable)          ← owns the native pointer, close() → nb_*_delete
├── HFClient, HFClientSync, HFClientBuilder, HFClientInner, HFBucket(Sync), ...
├── HFRepository<T extends RepoType>            ← Rust `HFRepository<T: RepoType>`
│   └── HFRepositoryRepoType{Any,Dataset,Kernel,Model,Space}
└── HFRepositorySync<T extends RepoType>         ← Rust `HFRepositorySync<T: RepoType>` (Cloneable)
    └── HFRepositorySyncRepoType{Any,Dataset,Kernel,Model,Space}
```

Traits are PascalCase interfaces implemented only by their genuine Rust
implementors (`ProgressHandler extends EmitEvent` mirrors Rust's blanket
`impl<T: ProgressHandler> EmitEvent for T`; the generator's blanket
`emit()`/`open()` stubs on unrelated classes were removed):

- `RepoType` (`singular()`/`plural()`/`urlPrefix()`) — sealed-trait markers
  `RepoTypeModel`, `RepoTypeDataset`, `RepoTypeSpace`, `RepoTypeKernel`,
  `RepoTypeAny`
- `ProgressHandler` (`onProgress`) — implemented by `BatchProgress`
- `EmitEvent` (`emit`) — super-interface of `ProgressHandler`
- `StreamFactory` (`open`) — implemented by `StreamSource`

Upcasts therefore type-check as in Rust, e.g.
`HFRepositorySync<RepoTypeModel> r = client.model("Qwen", "Qwen3-0.8B");` and
`r.repoType().singular()` returns `"model"`.

The library is loaded from, in order: `-Dnativebridge.hub.library.path`,
`-Dnativebridge.library.path`, the `/libhfhub_jni.so` classpath resource
(extracted by `Hfhub_jniNative.load()`), or `java.library.path`.

## Pure-Java replica usage (offline-first)

```java
import org.bytedeco.pytorch.llm.hub.HfHub;
import java.nio.file.*;
import java.util.Map;

Path cacheDir = Path.of(System.getenv("HF_HOME")).resolve("hub");
HfHub hub = HfHub.builder().cacheDir(cacheDir).offline(true).build();

// Seed a snapshot into the HF cache layout without network (tests, air-gapped CI):
hub.seedLocal("models", "acme/tiny-gpt2", "main", Map.of(
        "config.json", "{\"vocab_size\":50257}", "README.md", "# tiny"));

// Resolve exactly like huggingface_hub's snapshot_download / hf_hub_download:
Path snapshot = hub.snapshotDownload("acme/tiny-gpt2", "main");
Path config   = hub.hfHubDownload("acme/tiny-gpt2", "config.json");
String lic    = hub.readModelCard("acme/tiny-gpt2").license();

HfHub live = HfHub.fromEnv(); // HF_TOKEN / HF_ENDPOINT aware, online when needed
```

`HfCache` is layout-compatible with `huggingface_hub`
(`hub/models--<org>--<name>/{snapshots,refs,blobs}`), so snapshots seeded by
Java are consumable by Python and vice versa. `HfTransfer` provides parallel
chunked HTTP downloads with progress accounting (`downloadToFileParallel`).

## safetensors 0.5.0 audit

The Rust `hf-hub` crate carries no `safetensors` dependency (its
`SafeTensorsInfo` mirrors the Hub API JSON). For downloaded checkpoint files,
`SafetensorsFormat050` audits the **official safetensors 0.5.0** file format
(8-byte LE header length, JSON header with `dtype`/`shape`/`data_offsets`,
optional `__metadata__`, dtype set BOOL/U8/U16/U32/U64/I8/I16/I32/I64/F16/
BF16/F32/F64/F8_E4M3/F8_E5M2):

```java
import org.bytedeco.pytorch.llm.hub.SafetensorsFormat050;
var report = SafetensorsFormat050.audit(Path.of("model.safetensors"));
report.tensors().forEach(t -> System.out.println(t.name() + " " + t.dtype()));
if (!report.ok()) throw new IllegalStateException(report.errors().toString());
```

See `examples/SafetensorsAudit050Example.java`.

## Build from source

```bash
# 1) native .so from the Rust shim + JNI bridge in this repo
bash scripts/build-native.sh     # -> hfhub-native/src/main/resources/libhfhub_jni.so
# 2) java jars (glue + native), installs to ~/.m2
bash scripts/package.sh          # mvn clean install
```

Requirements: JDK 22+, Rust stable (for the shim), Maven, g++.
The prebuilt `linux-x86_64` `libhfhub_jni.so` is committed under
`hfhub-native/src/main/resources/` so step 1 is optional for Java-only users.

## Examples / stress tests

`examples/` (run via `scripts/run-examples.sh`):

- `OfflineSnapshotExample` — offline seeding + snapshot resolution (production serving pattern).
- `SafetensorsAudit050Example` — safetensors 0.5.0 structural audit of a real checkpoint (or a generated spec-conformant file).
- `NativeBridgeSmokeExample` — loads the transpiled native client from the jar (no network).
- `StressExample` — concurrent snapshot/revision resolution over a shared cache (default 16 threads × 200 repos × 5 rounds).
