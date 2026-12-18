#!/usr/bin/env bash
# Resume Week 2 queue after KV held-out finished but sweep/remaining steps did not run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG_KV="configs/experiments/kv_q8_prompt_cache.yaml"

STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
LOG="${ROOT}/results/baseline/week2_queue_resume_${STAMP}.log"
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
  ./scripts/run_baseline.sh --config "${rel}"
}

git_sync_push() {
  step "git sync (dashboard)"
  if ! git -C "${ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    return 0
  fi
  git -C "${ROOT}" pull --rebase origin main || {
    echo "WARNING: git pull --rebase failed; export is local only." >&2
    return 0
  }
  git -C "${ROOT}" push origin HEAD || echo "WARNING: git push still failed." >&2
}

step "log file: ${LOG}"

step "KV q8 + prompt cache — characterize only (held-out already archived)"
ensure_server "${CONFIG_KV}"
./scripts/run_baseline.sh --config "${CONFIG_KV}" --only characterize

run_experiment "configs/experiments/thinking_off_q8_cache.yaml"
run_experiment "configs/experiments/long_extra_q8_cache.yaml"

step "artifacts: phase_a2_quant_extras (imatrix + q4_k_m_imatrix GGUF)"
"${ROOT}/scripts/phase_a2_quant_extras.sh"

run_experiment "configs/experiments/q4_k_m_imatrix.yaml"

step "dashboard export"
./scripts/run_baseline.sh --only export
git_sync_push

step "DONE — resume queue finished"