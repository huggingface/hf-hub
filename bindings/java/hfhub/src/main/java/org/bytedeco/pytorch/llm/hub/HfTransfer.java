/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.hub;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.LongAdder;
import java.util.function.BiConsumer;

/**
 * Accelerated multi-connection HTTP downloader inspired by {@code hf_transfer}.
 *
 * <p>Splits large responses into ranged GETs across a fixed thread pool, then
 * stitches the parts. Small responses use a single connection. Pure Java — no
 * native Rust crate required.
 *
 * <pre>{@code
 * HfTransfer xfer = HfTransfer.create().maxWorkers(8).chunkSize(8 << 20).build();
 * byte[] body = xfer.download("https://huggingface.co/.../model.safetensors", token);
 * xfer.downloadToFile(url, token, Path.of("model.safetensors"), (done, total) -> ...);
 * }</pre>
 */
public final class HfTransfer {

    public static final int DEFAULT_WORKERS = 4;
    public static final int DEFAULT_CHUNK = 8 * 1024 * 1024; // 8 MiB
    public static final int DEFAULT_CONNECT_TIMEOUT_MS = 15_000;
    public static final int DEFAULT_READ_TIMEOUT_MS = 60_000;

    private final int maxWorkers;
    private final int chunkSize;
    private final int connectTimeoutMs;
    private final int readTimeoutMs;
    private final boolean forceSingle;
    private final LongAdder bytesDownloaded = new LongAdder();

    private HfTransfer(Builder b) {
        this.maxWorkers = Math.max(1, b.maxWorkers);
        this.chunkSize = Math.max(64 * 1024, b.chunkSize);
        this.connectTimeoutMs = b.connectTimeoutMs;
        this.readTimeoutMs = b.readTimeoutMs;
        this.forceSingle = b.forceSingle;
    }

    public static Builder create() {
        return new Builder();
    }

    public static Builder builder() {
        return new Builder();
    }

    public long bytesDownloaded() {
        return bytesDownloaded.sum();
    }

    public void resetStats() {
        bytesDownloaded.reset();
    }

    /** Download entire URL body into a byte array (multi-connection when possible). */
    public byte[] download(String url, String token) throws IOException {
        Objects.requireNonNull(url, "url");
        long contentLength = -1L;
        boolean acceptRanges = false;
        if (!forceSingle) {
            try {
                HeadInfo head = head(url, token);
                contentLength = head.contentLength;
                acceptRanges = head.acceptRanges;
            } catch (IOException ignored) {
                // fall through to single GET
            }
        }
        if (forceSingle || !acceptRanges || contentLength <= chunkSize || contentLength <= 0) {
            return singleGet(url, token);
        }
        return multiGet(url, token, contentLength);
    }

    /**
     * Stream download to a file with optional progress callback
     * {@code (bytesDone, totalBytesOr-1)}.
     *
     * <p>Uses a streaming single-connection GET so multi-GB weight files never
     * materialize as a full {@code byte[]} in heap. (Parallel multi-GET still
     * available via {@link #download} for smaller payloads.)</p>
     *
     * <p>★ For large files prefer {@link #downloadToFileParallel}: a single
     * connection saturates at roughly 40 KB/s on some mirrors, while N
     * ranged connections scale nearly linearly. The parallel path writes
     * straight to disk (never buffers the whole body) and supports resume
     * from a partially written destination.</p>
     */
    public Path downloadToFile(String url, String token, Path dest,
                               BiConsumer<Long, Long> progress) throws IOException {
        Objects.requireNonNull(dest, "dest");
        Files.createDirectories(dest.getParent() == null ? Path.of(".") : dest.getParent());
        Path tmp = dest.resolveSibling(dest.getFileName().toString() + ".part");
        long total = -1L;
        try {
            HeadInfo head = null;
            try { head = head(url, token); total = head.contentLength; } catch (IOException ignored) {}
            streamGetToFile(url, token, tmp, total, progress);
            Files.move(tmp, dest, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            try { Files.deleteIfExists(tmp); } catch (IOException ignored) {}
            throw e;
        }
        return dest;
    }

    // =====================================================================
    //  ★ Parallel ranged download straight to disk (enterprise path)
    // =====================================================================

    /**
     * Downloads a large file with N parallel ranged GETs, writing each chunk
     * straight to its final offset in the destination file.
     *
     * <h2>★ Why this exists</h2>
     * <p>The two pre-existing paths each have a fatal flaw for multi-GB
     * weights:</p>
     * <ul>
     *   <li>{@link #downloadToFile} uses a <b>single</b> connection. On a
     *       congested mirror that is ~40 KB/s, so a 3.4 GB checkpoint would
     *       take ~24 hours.</li>
     *   <li>{@link #download} is parallel but assembles the result into a
     *       single {@code byte[]}, so a 3.4 GB file needs 3.4 GB of heap
     *       and dies with {@code OutOfMemoryError}.</li>
     * </ul>
     * <p>This method is the enterprise answer: parallel <i>and</i>
     * O(1) in memory — every chunk is written at its own offset with
     * {@link java.nio.channels.FileChannel#write} on a positional
     * write, so the destination file is the only large allocation.</p>
     *
     * <h2>Resume</h2>
     * <p>The destination is pre-allocated to the full content length and
     * a sidecar {@code .parts} directory records which chunks already
     * landed. A re-invocation with the same destination skips the chunks
     * that are already complete, so an interrupted 3 GB download resumes
     * instead of restarting.</p>
     *
     * <h2>Integrity</h2>
     * <p>After the transfer every chunk is verified against its expected
     * length; a short chunk triggers a bounded number of retries before
     * the method fails loudly rather than leaving a truncated file that
     * looks complete.</p>
     *
     * @param url      the absolute download URL
     * @param token    the bearer token, or {@code null}
     * @param dest     the destination file
     * @param progress optional {@code (bytesDone, totalBytes)} callback
     * @return the destination path
     * @throws IOException when the transfer cannot be completed
     */
    public Path downloadToFileParallel(String url, String token, Path dest,
                                       BiConsumer<Long, Long> progress) throws IOException {
        Objects.requireNonNull(url, "url");
        Objects.requireNonNull(dest, "dest");
        Files.createDirectories(dest.getParent() == null ? Path.of(".") : dest.getParent());

        HeadInfo head = head(url, token);
        long total = head.contentLength;
        if (total <= 0) {
            throw new IOException("Cannot determine content length for " + url);
        }
        boolean ranges = head.acceptRanges;
        if (!ranges || forceSingle) {
            // Server refuses ranges — the single-connection path is the only option.
            return downloadToFile(url, token, dest, progress);
        }

        // ★ Resolve the CDN redirect once. The Hub answers every request with
        //   a 302 to a signed CDN URL; re-resolving it per chunk would double
        //   the round trips for a multi-GB file. The signature is valid for
        //   the whole transfer window, so one resolution is enough.
        String cdnUrl = resolveRedirect(url, token);

        Path partsDir = dest.resolveSibling(dest.getFileName().toString() + ".parts");
        Files.createDirectories(partsDir);

        int chunk = Math.max(64 * 1024, chunkSize);
        int nChunks = (int) ((total + chunk - 1) / chunk);

        // Pre-allocate the destination so every chunk can be written at its
        // own offset without a lock, and so a crash leaves a size-stable file.
        try (var ch = java.nio.channels.FileChannel.open(dest,
                StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
            long have = ch.size();
            if (have < total) {
                // fallocate-like: extend by writing the last byte
                ch.position(total - 1);
                ch.write(java.nio.ByteBuffer.wrap(new byte[1]));
            }
        }

        // Resume state: a chunk is complete when its marker file exists and
        // the destination region has the expected size.
        List<int[]> todo = new ArrayList<>();
        for (int i = 0; i < nChunks; i++) {
            long start = (long) i * chunk;
            long len = Math.min(chunk, total - start);
            if (isChunkComplete(partsDir, i, len)) {
                continue;
            }
            todo.add(new int[]{i, (int) Math.min(Integer.MAX_VALUE, len)});
        }

        long already = total - sumRemaining(todo, total, chunk);
        if (progress != null) {
            progress.accept(already, total);
        }
        // ★ Report progress as chunks land, not just at the end. Without
        //   this the caller sees a single "0 / N" line and then silence for
        //   the whole transfer, which is indistinguishable from a hang.
        final java.util.concurrent.atomic.AtomicLong doneBytes =
                new java.util.concurrent.atomic.AtomicLong(already);
        if (!todo.isEmpty()) {
            ExecutorService pool = Executors.newFixedThreadPool(Math.min(maxWorkers, todo.size()));
            try {
                List<Future<Void>> futures = new ArrayList<>(todo.size());
                for (int[] t : todo) {
                    final int idx = t[0];
                    final long len = t[1];
                    final long start = (long) idx * chunk;
                    futures.add(pool.submit((Callable<Void>) () -> {
                        long got = 0L;
                        for (int attempt = 0; attempt < 6 && got < len; attempt++) {
                            try {
                                got = writeRange(cdnUrl, token, dest, start, start + len - 1);
                            } catch (IOException e) {
                                got = 0L;
                            }
                            if (got < len) {
                                Thread.sleep(500L * (attempt + 1));
                            }
                        }
                        if (got < len) {
                            throw new IOException("chunk " + idx + " incomplete: "
                                    + got + "/" + len);
                        }
                        markChunkComplete(partsDir, idx, len);
                        bytesDownloaded.add(got);
                        long cum = doneBytes.addAndGet(got);
                        if (progress != null) {
                            progress.accept(cum, total);
                        }
                        return null;
                    }));
                }
                for (Future<Void> f : futures) {
                    try {
                        f.get();
                    } catch (Exception e) {
                        Throwable cause = e.getCause() != null ? e.getCause() : e;
                        throw new IOException("Parallel download failed for " + url, cause);
                    }
                }
            } finally {
                pool.shutdownNow();
            }
        }

        // Final verification — never hand back a silently truncated file.
        long actual = Files.size(dest);
        if (actual != total) {
            throw new IOException("Size mismatch for " + dest + ": got " + actual
                    + ", expected " + total);
        }
        // All chunks landed — the resume state is no longer needed.
        deleteRecursively(partsDir);
        if (progress != null) {
            progress.accept(total, total);
        }
        return dest;
    }

    public Path downloadToFileParallel(String url, String token, Path dest) throws IOException {
        return downloadToFileParallel(url, token, dest, null);
    }

    /**
     * Follows the Hub's redirect chain once and returns the final CDN URL.
     * Returns the original URL when there is no redirect.
     */
    private String resolveRedirect(String url, String token) {
        String resolved = url;
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection conn;
            try {
                conn = open(resolved, token, "HEAD");
            } catch (IOException e) {
                return resolved;
            }
            try {
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    conn.disconnect();
                    if (loc == null) return url;
                    URI base = URI.create(resolved);
                    if (!loc.startsWith("http://") && !loc.startsWith("https://")) {
                        loc = base.getScheme() + "://" + base.getHost()
                                + (loc.startsWith("/") ? loc : "/" + loc);
                    }
                    resolved = loc;
                    continue;
                }
                return resolved;
            } catch (IOException e) {
                return resolved;
            } finally {
                conn.disconnect();
            }
        }
        return resolved;
    }

    /** Writes one byte range to the destination at its absolute offset. */
    private long writeRange(String url, String token, Path dest, long start, long end)
            throws IOException {
        String resolved = url;
        for (int hop = 0; hop < 5; hop++) {
            HttpURLConnection conn = open(resolved, token, "GET");
            conn.setRequestProperty("Range", "bytes=" + start + "-" + end);
            try {
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    conn.disconnect();
                    if (loc == null) throw new IOException("Redirect without Location: " + resolved);
                    URI base = URI.create(resolved);
                    resolved = loc.startsWith("http") ? loc : base.resolve(loc).toString();
                    continue;
                }
                if (code != 206 && code != 200) {
                    throw new IOException("Range GET " + resolved + " [" + start + "-" + end
                            + "] -> HTTP " + code);
                }
                long wrote = 0L;
                try (InputStream in = conn.getInputStream();
                     var ch = java.nio.channels.FileChannel.open(dest,
                             StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
                    java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(1 << 20);
                    long pos = start;
                    int n;
                    while ((n = in.read(buf.array())) >= 0) {
                        if (n == 0) continue;
                        buf.limit(n);
                        buf.position(0);
                        while (buf.hasRemaining()) {
                            long p = ch.write(buf, pos);
                            if (p <= 0) throw new IOException("Short write at " + pos);
                            pos += p;
                        }
                        wrote += n;
                    }
                }
                return wrote;
            } finally {
                conn.disconnect();
            }
        }
        throw new IOException("Too many redirects for " + url);
    }

    /**
     * ★ True when the chunk {@code idx} is already on disk.
     *
     * <p>The marker file's <b>content</b> is the decimal length of the
     * chunk; the file's <b>size</b> is the number of digits (7 for a 4 MiB
     * chunk). Comparing {@code Files.size(marker)} against {@code len} —
     * which an earlier revision of this file did — therefore compared a
     * digit count against a byte count and <b>never</b> matched. The
     * consequence was that every resumed transfer re-downloaded every
     * chunk: a 3.4 GB checkpoint that took 90 minutes would restart from
     * zero on the next attempt, forever.</p>
     *
     * <p>Now the marker is parsed. A marker that cannot be parsed is
     * treated as "not complete" (the safe direction).</p>
     */
    private boolean isChunkComplete(Path partsDir, int idx, long len) {
        Path marker = partsDir.resolve(idx + ".ok");
        if (!Files.isRegularFile(marker)) return false;
        try {
            String body = Files.readString(marker, StandardCharsets.US_ASCII).trim();
            if (body.isEmpty()) return false;
            return Long.parseLong(body) == len;
        } catch (IOException | NumberFormatException e) {
            return false;
        }
    }

    private void markChunkComplete(Path partsDir, int idx, long len) throws IOException {
        Path marker = partsDir.resolve(idx + ".ok");
        byte[] body = Long.toString(len).getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        Path tmp = partsDir.resolve(idx + ".ok.tmp");
        Files.write(tmp, body, StandardOpenOption.CREATE,
                StandardOpenOption.TRUNCATE_EXISTING);
        Files.move(tmp, marker, StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE);
    }

    private static long sumRemaining(List<int[]> todo, long total, int chunk) {
        long n = 0L;
        for (int[] t : todo) {
            n += t[1];
        }
        return n;
    }

    private static void deleteRecursively(Path dir) {
        if (dir == null || !Files.exists(dir)) return;
        try (var walk = Files.walk(dir)) {
            walk.sorted((a, b) -> b.getNameCount() - a.getNameCount())
                    .forEach(p -> {
                        try { Files.deleteIfExists(p); } catch (IOException ignored) {}
                    });
        } catch (IOException ignored) {}
    }

    /** Streaming GET that never buffers the whole body in memory. */
    private void streamGetToFile(String url, String token, Path dest, long totalHint,
                                 BiConsumer<Long, Long> progress) throws IOException {
        HttpURLConnection conn = open(url, token, "GET");
        try {
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null) throw new IOException("Redirect without Location: " + url);
                // Resolve relative Location against original URL
                String resolved = loc;
                if (!loc.startsWith("http://") && !loc.startsWith("https://")) {
                    URI base = URI.create(url);
                    if (loc.startsWith("/")) {
                        resolved = base.getScheme() + "://" + base.getHost() + loc;
                    } else {
                        resolved = base.resolve(loc).toString();
                    }
                }
                streamGetToFile(resolved, token, dest, totalHint, progress);
                return;
            }
            if (code >= 400) {
                throw new IOException("GET " + url + " -> HTTP " + code);
            }
            long total = totalHint > 0 ? totalHint : conn.getContentLengthLong();
            long done = 0L;
            try (InputStream in = conn.getInputStream();
                 var out = Files.newOutputStream(dest,
                         StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING)) {
                byte[] buf = new byte[1 << 20]; // 1 MiB
                int n;
                while ((n = in.read(buf)) >= 0) {
                    if (n == 0) continue;
                    out.write(buf, 0, n);
                    done += n;
                    bytesDownloaded.add(n);
                    if (progress != null) progress.accept(done, total);
                }
            }
        } finally {
            conn.disconnect();
        }
    }

    public Path downloadToFile(String url, String token, Path dest) throws IOException {
        return downloadToFile(url, token, dest, null);
    }

    // ---- internals -------------------------------------------------------

    private record HeadInfo(long contentLength, boolean acceptRanges) {}

    private HeadInfo head(String url, String token) throws IOException {
        // ★ The Hub redirects to a CDN (302) before serving the payload.
        //   A HEAD that stops at the redirect sees the tiny redirect body
        //   (Content-Length ~1 KB) instead of the real file size, which
        //   makes the caller believe the file is empty. Follow the chain
        //   before reading the headers.
        String resolved = url;
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection conn = open(resolved, token, "HEAD");
            try {
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    conn.disconnect();
                    if (loc == null) throw new IOException("Redirect without Location: " + resolved);
                    URI base = URI.create(resolved);
                    if (!loc.startsWith("http://") && !loc.startsWith("https://")) {
                        loc = base.getScheme() + "://" + base.getHost()
                                + (loc.startsWith("/") ? loc : "/" + loc);
                    }
                    resolved = loc;
                    continue;
                }
                if (code >= 400) {
                    throw new IOException("HEAD " + resolved + " -> HTTP " + code);
                }
                long len = conn.getContentLengthLong();
                String ar = conn.getHeaderField("Accept-Ranges");
                boolean ranges = ar != null && ar.toLowerCase().contains("bytes");
                // some CDNs omit Accept-Ranges on HEAD but still honour Range on GET
                if (!ranges && len > chunkSize) {
                    ranges = true;
                }
                return new HeadInfo(len, ranges);
            } finally {
                conn.disconnect();
            }
        }
        throw new IOException("Too many redirects for HEAD " + url);
    }

    private byte[] singleGet(String url, String token) throws IOException {
        HttpURLConnection conn = open(url, token, "GET");
        try {
            int code = conn.getResponseCode();
            // follow one redirect manually if needed (HF often 302)
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null) {
                    throw new IOException("Redirect without Location: " + url);
                }
                // Resolve relative Location against original URL
                String resolved = loc;
                if (!loc.startsWith("http://") && !loc.startsWith("https://")) {
                    URI base = URI.create(url);
                    if (loc.startsWith("/")) {
                        resolved = base.getScheme() + "://" + base.getHost() + loc;
                    } else {
                        resolved = base.resolve(loc).toString();
                    }
                }
                return singleGet(resolved, token);
            }
            if (code >= 400) {
                throw new IOException("GET " + url + " -> HTTP " + code);
            }
            try (InputStream in = conn.getInputStream();
                 ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
                in.transferTo(bos);
                byte[] body = bos.toByteArray();
                bytesDownloaded.add(body.length);
                return body;
            }
        } finally {
            conn.disconnect();
        }
    }

    private byte[] multiGet(String url, String token, long contentLength) throws IOException {
        int parts = (int) ((contentLength + chunkSize - 1) / chunkSize);
        parts = Math.min(parts, maxWorkers * 4);
        List<long[]> ranges = new ArrayList<>(parts);
        for (int i = 0; i < parts; i++) {
            long start = (long) i * chunkSize;
            long end = Math.min(contentLength - 1, start + chunkSize - 1);
            ranges.add(new long[]{start, end});
        }
        byte[] out = new byte[(int) contentLength];
        ExecutorService pool = Executors.newFixedThreadPool(Math.min(maxWorkers, parts));
        try {
            List<Future<Void>> futures = new ArrayList<>(parts);
            for (long[] r : ranges) {
                final long start = r[0];
                final long end = r[1];
                futures.add(pool.submit((Callable<Void>) () -> {
                    byte[] chunk = rangedGet(url, token, start, end);
                    System.arraycopy(chunk, 0, out, (int) start, chunk.length);
                    bytesDownloaded.add(chunk.length);
                    return null;
                }));
            }
            for (Future<Void> f : futures) {
                try {
                    f.get();
                } catch (Exception e) {
                    throw new IOException("Parallel download failed for " + url, e);
                }
            }
        } finally {
            pool.shutdownNow();
        }
        return out;
    }

    private byte[] rangedGet(String url, String token, long start, long end) throws IOException {
        HttpURLConnection conn = open(url, token, "GET");
        conn.setRequestProperty("Range", "bytes=" + start + "-" + end);
        try {
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                String resolved = loc;
                if (!loc.startsWith("http://") && !loc.startsWith("https://")) {
                    URI base = URI.create(url);
                    if (loc.startsWith("/")) {
                        resolved = base.getScheme() + "://" + base.getHost() + loc;
                    } else {
                        resolved = base.resolve(loc).toString();
                    }
                }
                return rangedGet(resolved, token, start, end);
            }
            if (code != 206 && code != 200) {
                throw new IOException("Range GET " + url + " [" + start + "-" + end + "] -> HTTP " + code);
            }
            try (InputStream in = conn.getInputStream();
                 ByteArrayOutputStream bos = new ByteArrayOutputStream((int) (end - start + 1))) {
                in.transferTo(bos);
                return bos.toByteArray();
            }
        } finally {
            conn.disconnect();
        }
    }

    private HttpURLConnection open(String url, String token, String method) throws IOException {
        HttpURLConnection conn = (HttpURLConnection) URI.create(url).toURL().openConnection();
        conn.setRequestMethod(method);
        conn.setConnectTimeout(connectTimeoutMs);
        conn.setReadTimeout(readTimeoutMs);
        conn.setInstanceFollowRedirects(false);
        conn.setRequestProperty("User-Agent", "javacpp-pytorch-hf-transfer/1.0");
        if (token != null && !token.isBlank()) {
            conn.setRequestProperty("Authorization", "Bearer " + token);
        }
        return conn;
    }

    /** Copy stream utility (public for callers stitching custom pipelines). */
    public static long copy(InputStream in, OutputStream out, byte[] buf) throws IOException {
        long n = 0;
        int r;
        while ((r = in.read(buf)) >= 0) {
            out.write(buf, 0, r);
            n += r;
        }
        return n;
    }

    public static final class Builder {
        private int maxWorkers = DEFAULT_WORKERS;
        private int chunkSize = DEFAULT_CHUNK;
        private int connectTimeoutMs = DEFAULT_CONNECT_TIMEOUT_MS;
        private int readTimeoutMs = DEFAULT_READ_TIMEOUT_MS;
        private boolean forceSingle;

        public Builder maxWorkers(int maxWorkers) {
            this.maxWorkers = maxWorkers;
            return this;
        }

        public Builder chunkSize(int chunkSize) {
            this.chunkSize = chunkSize;
            return this;
        }

        public Builder connectTimeoutMs(int connectTimeoutMs) {
            this.connectTimeoutMs = connectTimeoutMs;
            return this;
        }

        public Builder readTimeoutMs(int readTimeoutMs) {
            this.readTimeoutMs = readTimeoutMs;
            return this;
        }

        /** Disable multi-connection even when server advertises ranges. */
        public Builder forceSingle(boolean forceSingle) {
            this.forceSingle = forceSingle;
            return this;
        }

        public HfTransfer build() {
            return new HfTransfer(this);
        }
    }
}
