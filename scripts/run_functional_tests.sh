#!/bin/bash
# Functional test suite for the llama.cpp CPU build on this machine.
#  1. build identification + detected CPU backend features
#  2. ggml kernel conformance tests (ctest)
#  3. end-to-end inference sanity (deterministic answers, 3 quants)
#  4. perplexity quality check on a small corpus (fp16 vs q8_0 vs q4_k_m)
# Results are logged to results/functional-<date>.log
set -u
BASE="$(cd "$(dirname "$0")/.." && pwd)"
BIN=$BASE/llama.cpp/build/bin
RESULTS=$BASE/results
M=$BASE/models
CORPUS=$BASE/scripts/corpus.txt
Q4=$M/qwen2.5-0.5b-instruct-q4_k_m.gguf
Q8=$M/qwen2.5-0.5b-instruct-q8_0.gguf
F16=$M/qwen2.5-0.5b-instruct-fp16.gguf
LOG=$RESULTS/functional-$(date +%Y%m%d-%H%M%S).log
mkdir -p "$RESULTS"

{
echo "===== llama.cpp pure-CPU functional test suite ====="
echo "date:   $(date)"
echo "host:   $(uname -r)  aarch64"
echo "cpus:   $(nproc) logical / 192 physical"
echo "load:   $(cat /proc/loadavg | cut -d' ' -f1-3)"
echo

echo "----- [1] build identification + detected backend features -----"
"$BIN/llama-cli" --version 2>&1 | head -2
echo
echo "----- [2] ggml CPU kernel conformance tests (ctest) -----"
cd "$BASE/llama.cpp/build"
ctest -N 2>&1 | tail -2
ctest --output-on-failure -j 8 2>&1 | grep -E '^\s*[0-9]+%|tests passed|tests failed|The following tests FAILED|^\s+[0-9]+ - ' | tail -20
echo
echo "----- [3] end-to-end inference sanity (temp=0, single turn) -----"
for Q in fp16 q8_0 q4_k_m; do
    echo "== quant: $Q =="
    "$BIN/llama-cli" -m "$M/qwen2.5-0.5b-instruct-$Q.gguf" -t 16 -tb 16 \
        --temp 0 -n 64 -st -p "请用一句话介绍长城。" 2>/dev/null | grep -A3 '^> 请' | head -4
    "$BIN/llama-cli" -m "$M/qwen2.5-0.5b-instruct-$Q.gguf" -t 16 -tb 16 \
        --temp 0 -n 48 -st -p "What is the capital of France? Answer briefly." 2>/dev/null | grep -A3 '^> What' | head -4
done
echo
echo "----- [4] perplexity quality check (all 3 quants, same corpus) -----"
for Q in fp16 q8_0 q4_k_m; do
    echo "== quant: $Q =="
    "$BIN/llama-perplexity" -m "$M/qwen2.5-0.5b-instruct-$Q.gguf" -f "$CORPUS" \
        -t 32 -c 512 2>&1 | grep -E 'Final estimate|too few|need at least' | tail -1
done
} | tee "$LOG"

echo
echo "Functional test log saved to $LOG"
