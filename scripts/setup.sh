#!/bin/bash
# One-click bootstrap of the CPU-only inference environment.
#  - clones upstream llama.cpp at a pinned commit (GitHub direct + CN mirrors)
#  - downloads Qwen2.5-0.5B-Instruct GGUF weights from ModelScope
#  - builds pure-CPU binaries (no GPU backends)
# Usage: scripts/setup.sh
set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=8e23278c7c36f4429fb237467d50e2935a91e655
MIRROR_URLS=(
  "https://github.com/ggml-org/llama.cpp.git"
  "https://ghfast.top/https://github.com/ggml-org/llama.cpp.git"
  "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp.git"
)
MS_BASE="https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master"
QUANTS="q4_k_m q8_0 fp16"

echo "== [1/3] clone llama.cpp (pinned commit $COMMIT) =="
mkdir -p "$BASE" && cd "$BASE"
if [ ! -d llama.cpp/src ]; then
    ok=0
    for u in "${MIRROR_URLS[@]}"; do
        echo "trying: $u"
        if git clone --quiet "$u" llama.cpp; then ok=1; break; fi
        rm -rf llama.cpp
    done
    [ "$ok" = 1 ] || { echo "ERROR: all clone attempts failed"; exit 1; }
fi
cd llama.cpp
git checkout -q "$COMMIT" 2>/dev/null || echo "warn: cannot pin commit (using default)"

echo "== [2/3] download GGUF models from ModelScope =="
mkdir -p "$BASE/models" && cd "$BASE/models"
for q in $QUANTS; do
    f="qwen2.5-0.5b-instruct-$q.gguf"
    if [ ! -s "$f" ]; then
        echo "downloading $f ..."
        wget -q -c "$MS_BASE/$f" -O "$f"
    fi
done
ls -la

echo "== [3/3] build (CPU only, see scripts/build.sh for flags) =="
bash "$BASE/scripts/build.sh" 64

echo
echo "Done. Try:"
echo "  $BASE/scripts/chat.sh '请用一句话介绍长城。'"
echo "  $BASE/scripts/run_functional_tests.sh"
echo "  $BASE/scripts/run_bench.sh"
