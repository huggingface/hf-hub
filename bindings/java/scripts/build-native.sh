#!/usr/bin/env bash
# Build libhfhub_jni.so from this repo's Rust shim + JNI bridge.
# Requires: cargo (rustup), g++, JDK headers (jni.h), and the hf-hub crate
# at ../../../../hf-hub relative to native/shim/Cargo.toml (this repo).
set -euo pipefail
cd "$(dirname "$0")/.."   # bindings/java
export PATH="$HOME/.cargo/bin:$PATH"
JAVA_HOME="${JAVA_HOME:-$(dirname $(dirname $(readlink -f $(which javac))))}"

echo "== [1/3] cargo build --release (native/shim -> ../../../../hf-hub, crate 1.1.0) =="
cargo build --release --manifest-path native/shim/Cargo.toml
STATIC_LIB=native/shim/target/release/libnb_hf_hub.a
test -f "$STATIC_LIB" || { echo "missing $STATIC_LIB"; exit 1; }

echo "== [2/3] link JNI bridge =="
OUT=hfhub-native/src/main/resources/libhfhub_jni.so
mkdir -p "$(dirname "$OUT")"
g++ -O2 -fPIC -shared -std=c++17 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -Inative/include \
  native/jni/hfhub_jni.cpp \
  "$STATIC_LIB" -lpthread -ldl -o "$OUT"
echo "== [3/3] verify =="
ls -lh "$OUT"
nm -D "$OUT" | grep -E " T Java_ai_huggingface_hfhub" | head -5
echo "native build OK -> $OUT"
