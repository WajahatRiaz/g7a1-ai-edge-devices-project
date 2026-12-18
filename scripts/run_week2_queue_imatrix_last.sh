#!/usr/bin/env bash
# Sequential Week 2 queue: KV+cache → thinking off → long_extra → imatrix build → Q4 imatrix measure → export.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
LOG="${ROOT}/results/baseline/week2_queue_${STAMP}.log"
mkdir -p "${ROOT}/results/baseline"

exec > >(tee -a "${LOG}") 2>&1

step() {
  echo ""
  echo "################################################################"
  echo "# $(date -Is) — $*"
  echo "################################################################"
}

run_experiment() {
  local rel="$1"
  step "experiment: ${rel}"
  "${ROOT}/scripts/week2_run_experiment.sh" "${rel}"
}

step "log file: ${LOG}"

run_experiment "configs/experiments/kv_q8_prompt_cache.yaml"
run_experiment "configs/experiments/thinking_off_q8_cache.yaml"
run_experiment "configs/experiments/long_extra_q8_cache.yaml"

step "artifacts: phase_a2_quant_extras (imatrix + q4_k_m_imatrix GGUF)"
"${ROOT}/scripts/phase_a2_quant_extras.sh"

run_experiment "configs/experiments/q4_k_m_imatrix.yaml"

step "dashboard export + git sync"
"${ROOT}/scripts/run_baseline.sh" --only export
if git -C "${ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "${ROOT}" pull --rebase origin main || true
  git -C "${ROOT}" push origin HEAD || echo "WARNING: final git push failed." >&2
fi

step "DONE — all steps finished"