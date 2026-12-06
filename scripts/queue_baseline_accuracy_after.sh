#!/usr/bin/env bash
# Wait for Q8+prompt-cache measurement, then run full 12-task baseline accuracy.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LOG="${ROOT}/results/baseline/run_test_accuracy_baseline.log"
MATCH="configs/experiments/q8_prompt_cache.yaml"

echo "=== Queued: full 12-task baseline accuracy (after ${MATCH}) ==="

while pgrep -f "week2_run_experiment.sh ${MATCH}" >/dev/null \
  || pgrep -f "run_baseline.sh --config ${MATCH}" >/dev/null \
  || pgrep -f "run_harness.sh --config ${MATCH}" >/dev/null \
  || pgrep -f "characterize_baseline.py --config.*q8_prompt_cache" >/dev/null; do
  echo "$(date -Is) waiting for presentation (q8_prompt_cache) job..."
  sleep 120
done

echo "$(date -Is) presentation job done; starting baseline accuracy"
pkill -f llama-server 2>/dev/null || true
sleep 2

A1_CONFIG=configs/baseline.yaml ./scripts/start_server.sh >>"${ROOT}/results/baseline/llama-server.log" 2>&1 &

for _ in $(seq 1 90); do
  if curl -fsS --max-time 5 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

CONFIG=configs/baseline.yaml ./scripts/run_test_accuracy.sh 2>&1 | tee -a "${LOG}"
echo "=== Baseline 12-task accuracy finished $(date -Is) ==="