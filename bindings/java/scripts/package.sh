#!/usr/bin/env bash
# Build + install org.bytedeco:hfhub{,-native}:1.1.0-1.5.14 to ~/.m2
set -euo pipefail
cd "$(dirname "$0")/.."
mvn -q clean install -DskipTests
echo "== artifacts =="
ls -lh hfhub/target/*.jar hfhub-native/target/*.jar
