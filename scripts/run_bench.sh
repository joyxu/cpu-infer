#!/bin/bash
# Performance benchmark suite (pure CPU) via llama-bench:
#  A. thread scaling      : pp512 + tg128 at t = 1..384 (q4_k_m)
#  B. quantization impact : fp16 vs q8_0 vs q4_k_m at 192 threads
#  C. longer prefill      : pp2048 + tg256 at 192 threads
# Results logged to results/bench-<date>.log (+ .csv)
set -u
BASE="$(cd "$(dirname "$0")/.." && pwd)"
BIN=$BASE/llama.cpp/build/bin
M=$BASE/models
RESULTS=$BASE/results
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$RESULTS/bench-$STAMP.log
CSV=$RESULTS/bench-$STAMP.csv
mkdir -p "$RESULTS"
Q4=$M/qwen2.5-0.5b-instruct-q4_k_m.gguf
Q8=$M/qwen2.5-0.5b-instruct-q8_0.gguf
F16=$M/qwen2.5-0.5b-instruct-fp16.gguf

{
echo "===== llama.cpp CPU performance suite ====="
echo "date: $(date)   host cores: $(nproc) logical   load: $(cut -d' ' -f1-3 /proc/loadavg)"

echo
echo "----- [A] thread scaling (q4_k_m, pp512 + tg128) -----"
"$BIN/llama-bench" -m "$Q4" \
    -t 1,2,4,8,16,32,64,96,128,192,384 \
    -p 512 -n 128 -r 3 --progress

echo
echo "----- [B] quantization impact (t=192, pp512 + tg128) -----"
"$BIN/llama-bench" -m "$F16" -m "$Q8" -m "$Q4" \
    -t 192 -p 512 -n 128 -r 3 --progress

echo
echo "----- [C] long prefill (t=192, pp2048 + tg256) -----"
"$BIN/llama-bench" -m "$Q4" -t 192 -p 2048 -n 256 -r 3 --progress
} | tee "$LOG"

# keep the machine-readable rows (markdown table) — all of them this time
grep -E '^\|' "$LOG" > "$CSV"
echo
echo "bench log:  $LOG"
echo "bench rows: $CSV"
