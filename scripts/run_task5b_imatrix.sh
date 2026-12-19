#!/usr/bin/env bash
# Task 5b — measure Q4_K_M + imatrix on Pi (generic Q4 already on dashboard).
# Skips host imatrix/quantize when GGUFs exist (see phase_a2_quant_extras.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${A1_CONFIG:-configs/experiments/q4_k_m_imatrix.yaml}"
LOG="${ROOT}/results/baseline/task5b_imatrix.log"
IMATRIX="${ROOT}/models/qwen3-1.7b.imatrix.gguf"
Q4_IMATRIX="${ROOT}/models/qwen3-1.7b-q4_k_m_imatrix.gguf"

mkdir -p "${ROOT}/results/baseline"
: >"${LOG}"

exec > >(tee -a "${LOG}") 2>&1

echo "==> Task 5b started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "==> Config: ${CONFIG}"

for f in "${IMATRIX}" "${Q4_IMATRIX}"; do
  if [[ ! -f "${f}" ]]; then
    echo "Missing GGUF: ${f}" >&2
    echo "Expected prebuilt files from Hugging Face or phase_a2_quant_extras.sh" >&2
    exit 1
  fi
done
ls -lh "${IMATRIX}" "${Q4_IMATRIX}"

echo "==> Artifacts check (skip build when present)"
SKIP_Q4_GENERIC=1 SKIP_IMATRIX_BUILD=1 SKIP_Q4_IMATRIX_QUANT=1 \
  "${ROOT}/scripts/phase_a2_quant_extras.sh"

echo "==> Pi measure: session (held-out 118) + characterize + export"
export_args=()
if [[ "${A1_NO_GIT_PUSH:-}" == 1 || "${A1_NO_GIT_PUBLISH:-}" == 1 ]]; then
  export A1_NO_GIT_PUBLISH=1
fi
"${ROOT}/scripts/week2_run_experiment.sh" "${CONFIG}"

echo "==> Task 5b finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"