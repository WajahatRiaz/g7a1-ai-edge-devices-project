#!/usr/bin/env bash
# Task 8b — harness on tasks outside the train/test trace set (demo_live.jsonl).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${A1_CONFIG:-configs/experiments/q8_prompt_cache.yaml}"
TASKS="${A1_DEMO_TASKS:-data/tasks/demo_live.jsonl}"

if ! curl -fsS --max-time 5 "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
  echo "llama-server not healthy. Start: ./scripts/start_final_stack.sh" >&2
  exit 1
fi

echo "==> Task 8b — live demo harness (not in held-out 12-test)"
echo "==> Config: ${CONFIG}"
echo "==> Tasks: ${TASKS}"

export A1_RESULTS_DIR="${ROOT}/results/baseline/demo_live"
mkdir -p "${A1_RESULTS_DIR}"

./scripts/run_harness.sh \
  --config "${CONFIG}" \
  --split demo_live \
  --tasks-file "${TASKS}" \
  --no-long-context