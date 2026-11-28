#!/bin/bash
# Build the pure-CPU llama.cpp (no GPU backends) with clang-17 native.
# Usage: build.sh [jobs]
set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
JOBS=${1:-64}
cd "$BASE/llama.cpp"
cmake -B build -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j "$JOBS"
echo "== build done =="
ls -la build/bin/ | head -30
