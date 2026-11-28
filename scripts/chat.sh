#!/bin/bash
# LiteCPU-style wrapper over llama.cpp (pure CPU build) on this machine.
# Usage: chat.sh [prompt] [quant] [threads]
#   chat.sh                          # interactive chat, q4_k_m, 16 threads
#   chat.sh "介绍一下你自己"          # one-shot Chinese answer
#   chat.sh "hello" q8_0 32           # choose quant + threads
set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
BIN=$BASE/llama.cpp/build/bin
QUANT=${2:-q4_k_m}
THREADS=${3:-16}
MODEL=$BASE/models/qwen2.5-0.5b-instruct-${QUANT}.gguf
PROMPT="$1"

if [ ! -x "$BIN/llama-cli" ]; then
    echo "llama-cli not built yet at $BIN — run scripts/build.sh first" >&2
    exit 1
fi

ARGS=(-m "$MODEL" -t "$THREADS" -tb "$THREADS" -c 4096 --temp 0.7)
if [ -n "$PROMPT" ]; then
    "$BIN/llama-cli" "${ARGS[@]}" -p "$PROMPT" -n 256 -st
else
    "$BIN/llama-cli" "${ARGS[@]}" \
        -sys "You are a helpful assistant running fully on CPU via llama.cpp."
fi
