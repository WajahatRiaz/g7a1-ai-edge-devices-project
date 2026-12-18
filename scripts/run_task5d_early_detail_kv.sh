#!/usr/bin/env bash
# Task 5d — KV cache q8_0 on both early-detail test tasks (BF16 weights, stateless client).
# Stops any llama-server, starts kv_q8_0 stack, runs harness per task, exports dashboard.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${A1_CONFIG:-configs/experiments/kv_q8_0.yaml}"
LOG="${ROOT}/results/baseline/task5d_early_detail_kv.log"
mkdir -p "${ROOT}/results/baseline"
: >"${LOG}"

TASKS=(
  long_extra_01_early_price
  long_extra_02_early_order_id
)

exec > >(tee -a "${LOG}") 2>&1

echo "==> Task 5d started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "==> Config: ${CONFIG}"

if [[ ! -f "${ROOT}/${CONFIG}" ]]; then
  echo "Missing config: ${ROOT}/${CONFIG}" >&2
  exit 1
fi

pkill -f llama-server 2>/dev/null || true
sleep 2

SERVER_LOG="${ROOT}/results/baseline/llama-server.log"
echo "==> Starting server (${CONFIG})"
A1_CONFIG="${CONFIG}" ./scripts/start_server.sh >>"${SERVER_LOG}" 2>&1 &

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
echo "==> Waiting for ${BASE_URL}/health"
for _ in $(seq 1 90); do
  if curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null 2>&1; then
    echo "==> Server healthy"
    break
  fi
  sleep 2
done
curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null || {
  echo "Server failed health check; see ${SERVER_LOG}" >&2
  exit 1
}

baseline_args=(--config "${CONFIG}" --only session --split test --no-export)
if [[ "${A1_NO_GIT_PUSH:-}" == 1 ]]; then
  export A1_NO_GIT_PUSH=1
fi

for task_id in "${TASKS[@]}"; do
  echo "==> Harness task ${task_id}"
  ./scripts/run_baseline.sh "${baseline_args[@]}" --task-id "${task_id}"
done

echo "==> Export dashboard"
export_args=(--config "${CONFIG}" --only export)
if [[ "${A1_NO_GIT_PUSH:-}" == 1 ]]; then
  export_args+=(--no-git-push)
fi
./scripts/run_baseline.sh "${export_args[@]}"

echo "==> Task 5d finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"