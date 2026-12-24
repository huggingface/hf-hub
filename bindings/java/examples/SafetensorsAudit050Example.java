import org.bytedeco.pytorch.llm.hub.SafetensorsFormat050;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.Map;

/**
 * safetensors 0.5.0 production audit: audits a real checkpoint file given as
 * arg[0], or writes a minimal spec-conformant file (one F32 tensor) and audits it.
 */
public class SafetensorsAudit050Example {
    static Path writeTinyFile050(Path out) throws Exception {
        // header must be self-consistent: recompute with padded-length fixpoint
        String header = "{\"__metadata__\":{\"format\":\"pt\"},\"weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
        for (int i = 0; i < 4; i++) {
            String h = "{\"__metadata__\":{\"format\":\"pt\"},\"weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":["
                    + (8 + pad(header)) + "," + (8 + pad(header) + 16) + "]}}";
            header = h;
            if (h.getBytes(StandardCharsets.UTF_8).length == pad(h)) break;
        }
        byte[] hb = header.getBytes(StandardCharsets.UTF_8);
        byte[] padded = new byte[pad(header)];
        System.arraycopy(hb, 0, padded, 0, hb.length);
        java.util.Arrays.fill(padded, hb.length, padded.length, (byte) ' ');
        ByteBuffer data = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1f).putFloat(2f).putFloat(3f).putFloat(4f);
        try (var fos = Files.newOutputStream(out)) {
            fos.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(padded.length).array());
            fos.write(padded);
            fos.write(data.array());
        }
        return out;
    }
    static int headerLen(String h, int unused) { return pad(h); }
    static int pad(String h) {
        int len = h.getBytes(StandardCharsets.UTF_8).length;
        return len + (8 - (len % 8)) % 8; // safetensors writers pad header to 8-byte alignment
    }

    public static void main(String[] args) throws Exception {
        Path f;
        SafetensorsFormat050.AuditReport r;
        if (args.length > 0) {
            f = Path.of(args[0]);
            r = SafetensorsFormat050.audit(f);
        } else {
            f = writeTinyFile050(Files.createTempFile("tiny-050", ".safetensors"));
            r = SafetensorsFormat050.audit(f);
        }
        System.out.println("spec=safetensors-" + SafetensorsFormat050.SPEC_VERSION);
        System.out.println("file=" + f + " size=" + r.fileSize() + " header=" + r.headerLength());
        r.tensors().forEach(t -> System.out.printf("  %s dtype=%s bytes=[%d,%d)%n", t.name(), t.dtype(), t.start(), t.end()));
        System.out.println("tensorBytes=" + r.totalTensorBytes() + " ok=" + r.ok() + " errors=" + r.errors());
        if (!r.ok()) throw new IllegalStateException("audit failed: " + r.errors());
        System.out.println("SAFETENSORS_050_AUDIT_OK");
        Map.of(); // keep Map import used in docs snippets symmetry
    }
}
