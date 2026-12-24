#!/usr/bin/env bash
# Compile/run the examples in examples/ against the built jars.
# Usage: scripts/run-examples.sh [OfflineSnapshotExample|SafetensorsAudit050Example [file]|NativeBridgeSmokeExample|StressExample [threads repos rounds]]
set -euo pipefail
cd "$(dirname "$0")/.."
CP="hfhub/target/classes:hfhub-native/target/classes"
mkdir -p /tmp/hfhub_examples
javac -cp "$CP" -d /tmp/hfhub_examples \
  examples/OfflineSnapshotExample.java examples/SafetensorsAudit050Example.java \
  examples/NativeBridgeSmokeExample.java examples/StressExample.java
case "${1:-OfflineSnapshotExample}" in
  OfflineSnapshotExample)     java -cp "/tmp/hfhub_examples:$CP" OfflineSnapshotExample ;;
  SafetensorsAudit050Example) shift || true; java -cp "/tmp/hfhub_examples:$CP" SafetensorsAudit050Example "$@" ;;
  NativeBridgeSmokeExample)   java -cp "/tmp/hfhub_examples:$CP" NativeBridgeSmokeExample "${@:2}" ;;
  StressExample)              shift || true; java -cp "/tmp/hfhub_examples:$CP" StressExample "$@" ;;
  *) echo "unknown example: $1" >&2; exit 2 ;;
esac
