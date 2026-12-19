#!/usr/bin/env bash
# Optional Tasks 5f / 5g — mixed KV cache: --cache-type-k q8_0 --cache-type-v q4_0.
# Waits for Task 8 (run_task8_week3.sh) to finish if that job is still running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LOG="${ROOT}/results/baseline/task5fg_mixed_kv.log"
TASK8_LOG="${ROOT}/results/baseline/task8_week3.log"
CONFIGS=(
  configs/experiments/kv_k_q8_v_q4.yaml
  configs/experiments/q8_cache_kv_k_q8_v_q4.yaml
)

mkdir -p "${ROOT}/results/baseline"
exec > >(tee -a "${LOG}") 2>&1

echo "==> Task 5f/5g (mixed KV K=q8_0 V=q4_0) started $(date -u +%Y-%m-%dT%H:%M:%SZ)"

wait_for_task8() {
  if [[ ! -f "${TASK8_LOG}" ]]; then
    return 0
  fi
  if grep -q "==> Task 8 finished" "${TASK8_LOG}" 2>/dev/null; then
    echo "==> Task 8 already finished"
    return 0
  fi
  echo "==> Waiting for Task 8 to finish (see ${TASK8_LOG})"
  for _ in $(seq 1 240); do
    if grep -q "==> Task 8 finished" "${TASK8_LOG}" 2>/dev/null; then
      echo "==> Task 8 finished — continuing"
      return 0
    fi
    if ! pgrep -f run_task8_week3 >/dev/null 2>&1; then
      echo "==> Task 8 process ended (continuing whether or not log says finished)"
      return 0
    fi
    sleep 30
  done
  echo "WARN: Task 8 wait timed out; continuing anyway" >&2
}

wait_for_task8
sleep 3
pkill -f llama-server 2>/dev/null || true
sleep 2

export A1_NO_GIT_PUSH=1
for cfg in "${CONFIGS[@]}"; do
  echo "==> Experiment: ${cfg} (5g BF16 mixed, then 5f Q8+cache mixed)"
  "${ROOT}/scripts/week2_run_experiment.sh" "${cfg}"
done

echo "==> Final export"
./scripts/run_baseline.sh --only export --no-git-push

echo "==> Task 5f/5g finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"