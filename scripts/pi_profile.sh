#!/usr/bin/env bash
# On the Pi, with no other server competing for memory bandwidth.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/final/profile
mkdir -p "$out" build
g++ -O3 -fopenmp -std=c++17 scripts/stream_copy.cpp -o build/stream-copy
OMP_NUM_THREADS=4 OMP_PROC_BIND=close taskset -c 0-3 build/stream-copy > "$out/bandwidth.json"
export LD_LIBRARY_PATH="$PWD/build/llama.cpp/bin:${LD_LIBRARY_PATH:-}"
taskset -c 0-3 build/llama.cpp/bin/llama-bench \
  -m models/qwen3-1.7b-q8_0.gguf -p 0 -n 32 -t 1,2,3,4 -r 3 -o json > "$out/threads.json"
.venv/bin/python scripts/final_runs.py threads baseline
