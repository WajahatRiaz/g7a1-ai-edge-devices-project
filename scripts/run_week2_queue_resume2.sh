#!/usr/bin/env bash
# Resume after KV sweep + thinking-off held-out (characterize onward).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export A1_NO_GIT_PUBLISH=1

STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
LOG="${ROOT}/results/baseline/week2_queue_resume2_${STAMP}.log"
mkdir -p "${ROOT}/results/baseline"

exec > >(tee -a "${LOG}") 2>&1

step() {
  echo ""
  echo "################################################################"
  echo "# $(date -Is) — $*"
  echo "################################################################"
}

ensure_server() {
  local rel="$1"
  pkill -f llama-server 2>/dev/null || true
  sleep 1
  echo "==> Starting llama-server for ${rel}"
  A1_CONFIG="${rel}" ./scripts/start_server.sh >>"${ROOT}/results/baseline/llama-server.log" 2>&1 &
  for _ in $(seq 1 90); do
    curl -fsS --max-time 5 http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    sleep 2
  done
  echo "Server did not become healthy" >&2
  exit 1
}

run_experiment() {
  local rel="$1"
  step "experiment: ${rel}"
  ensure_server "${rel}"
  ./scripts/week2_run_experiment.sh "${rel}"
}

git_sync_push() {
  step "dashboard export + git sync"
  ./scripts/run_baseline.sh --only export
  if ! git -C "${ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    return 0
  fi
  git -C "${ROOT}" add docs/data/dashboard.json
  if ! git -C "${ROOT}" diff --cached --quiet; then
    git -C "${ROOT}" commit -m "Update dashboard after Week 2 queue resume."
  fi
  git -C "${ROOT}" pull --rebase origin main || echo "WARNING: pull --rebase failed." >&2
  git -C "${ROOT}" push origin HEAD || echo "WARNING: push failed." >&2
}

step "log file: ${LOG}"

step "thinking off — characterize only"
ensure_server "configs/experiments/thinking_off_q8_cache.yaml"
./scripts/run_baseline.sh --config configs/experiments/thinking_off_q8_cache.yaml --only characterize --no-git-push

run_experiment "configs/experiments/long_extra_q8_cache.yaml"

step "artifacts: phase_a2_quant_extras"
"${ROOT}/scripts/phase_a2_quant_extras.sh"

run_experiment "configs/experiments/q4_k_m_imatrix.yaml"

git_sync_push

step "DONE — resume2 finished"