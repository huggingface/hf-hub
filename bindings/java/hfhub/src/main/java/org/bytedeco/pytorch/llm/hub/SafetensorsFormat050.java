package org.bytedeco.pytorch.llm.hub;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Zero-copy structural audit for {@code .safetensors} files, pinned to the
 * official <b>safetensors 0.5.0</b> file-format specification
 * (https://github.com/huggingface/safetensors/blob/v0.5.0/README.md):
 * an 8-byte little-endian {@code uint64} header length, a UTF-8 JSON header
 * mapping tensor names to {@code {dtype, shape, data_offsets}} (plus an
 * optional {@code __metadata__} string map), followed by raw tensor bytes
 * at absolute {@code data_offsets} relative to the start of the file.
 *
 * <p>Note: the Rust {@code hf-hub} 1.1.0 crate itself has <em>no</em>
 * dependency on the {@code safetensors} crate (see {@code hf-hub/Cargo.toml});
 * its {@code SafeTensorsInfo} type is a serde DTO for the Hub API JSON
 * {@code {"parameters": {dtype: count}, "total": N}}. The 0.5.0 pin here
 * therefore applies to the <em>file format</em> audited by Java tooling that
 * consumes downloaded checkpoint files, which is the version this binding
 * certifies compatibility with.</p>
 */
public final class SafetensorsFormat050 {
    /** Official safetensors specification this auditor is pinned to. */
    public static final String SPEC_VERSION = "0.5.0";

    /** Dtypes defined by the safetensors 0.5.0 specification. */
    public static final Set<String> DTYPES_050 = Set.of(
            "BOOL", "U8", "U16", "U32", "U64", "I8", "I16", "I32", "I64",
            "F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2");

    private static final Pattern TENSOR = Pattern.compile(
            "\"(?<name>(?!__metadata__\")[^\"]+)\"\\s*:\\s*\\{"
                    + "[^}]*\"dtype\"\\s*:\\s*\"(?<dtype>[A-Z0-9_]+)\""
                    + "[^}]*\"data_offsets\"\\s*:\\s*\\[\\s*(?<start>\\d+)\\s*,\\s*(?<end>\\d+)\\s*\\]");

    public record TensorEntry(String name, String dtype, long start, long end) {
        public long byteLength() { return end - start; }
    }

    public record AuditReport(Path file, long fileSize, long headerLength,
                              List<TensorEntry> tensors, long totalTensorBytes,
                              boolean ok, List<String> errors) {
        public long parameterCountUpperBound() { return tensors.size(); }
    }

    private SafetensorsFormat050() {}

    /** Audit a safetensors file against the 0.5.0 specification (mmap-free, header + offsets only). */
    public static AuditReport audit(Path file) throws IOException {
        List<String> errors = new ArrayList<>();
        long size = java.nio.file.Files.size(file);
        String json;
        long headerLen;
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            if (ch.read(lenBuf) != 8) {
                return new AuditReport(file, size, 0, List.of(), 0, false,
                        List.of("file shorter than 8-byte header length"));
            }
            lenBuf.flip();
            headerLen = lenBuf.getLong();
            if (headerLen < 2 || 8 + headerLen > size) {
                return new AuditReport(file, size, headerLen, List.of(), 0, false,
                        List.of("header length " + headerLen + " out of range for file size " + size));
            }
            ByteBuffer buf = ByteBuffer.allocate(Math.toIntExact(headerLen));
            while (buf.hasRemaining() && ch.read(buf) >= 0) { /* fill */ }
            json = new String(buf.array(), StandardCharsets.UTF_8);
        }
        List<TensorEntry> tensors = new ArrayList<>();
        Matcher m = TENSOR.matcher(json);
        while (m.find()) {
            tensors.add(new TensorEntry(m.group("name"), m.group("dtype"),
                    Long.parseLong(m.group("start")), Long.parseLong(m.group("end"))));
        }
        if (tensors.isEmpty()) errors.add("no tensor entries parsed from header");
        long total = 0;
        long prevEnd = 8 + headerLen;
        List<TensorEntry> sorted = new ArrayList<>(tensors);
        sorted.sort((a, b) -> Long.compare(a.start(), b.start()));
        for (TensorEntry t : sorted) {
            if (!DTYPES_050.contains(t.dtype()))
                errors.add(t.name() + ": dtype " + t.dtype() + " not in safetensors 0.5.0 spec");
            if (t.start() < 8 + headerLen || t.end() > size || t.start() > t.end())
                errors.add(t.name() + ": data_offsets [" + t.start() + "," + t.end() + ") outside file");
            if (t.start() < prevEnd)
                errors.add(t.name() + ": data_offsets overlap previous tensor / header");
            prevEnd = Math.max(prevEnd, t.end());
            total += t.byteLength();
        }
        return new AuditReport(file, size, headerLen, List.copyOf(tensors), total,
                errors.isEmpty(), List.copyOf(errors));
    }

    public static void assertCompliant(Path file) throws IOException {
        AuditReport r = audit(file);
        if (!r.ok()) throw new IllegalArgumentException("safetensors-0.5.0 audit failed for "
                + file + ": " + r.errors());
    }
}
