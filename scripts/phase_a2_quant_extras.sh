#!/usr/bin/env bash
# Second quant tier + imatrix (manual pending items).
# Skips steps when output files already exist, or when SKIP_*=1 (see run_task5b_imatrix.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

IMATRIX="${ROOT}/models/qwen3-1.7b.imatrix.gguf"
Q4_GENERIC="${ROOT}/models/qwen3-1.7b-q4_k_m.gguf"
Q4_IMATRIX="${ROOT}/models/qwen3-1.7b-q4_k_m_imatrix.gguf"

should_skip() {
  local flag="$1" path="$2"
  [[ "${!flag:-}" == 1 ]] && return 0
  [[ -f "${path}" ]] && return 0
  return 1
}

if should_skip SKIP_Q4_GENERIC "${Q4_GENERIC}"; then
  echo "==> Skip Q4_K_M (generic): ${Q4_GENERIC} present or SKIP_Q4_GENERIC=1"
else
  echo "==> Q4_K_M (generic quant)"
  "${ROOT}/scripts/quantize_weights.sh" Q4_K_M
fi

if should_skip SKIP_IMATRIX_BUILD "${IMATRIX}"; then
  echo "==> Skip imatrix build: ${IMATRIX} present or SKIP_IMATRIX_BUILD=1"
else
  echo "==> Importance matrix from project task text"
  "${ROOT}/scripts/build_imatrix.sh"
fi

if should_skip SKIP_Q4_IMATRIX_QUANT "${Q4_IMATRIX}"; then
  echo "==> Skip Q4_K_M + imatrix quant: ${Q4_IMATRIX} present or SKIP_Q4_IMATRIX_QUANT=1"
else
  echo "==> Q4_K_M with imatrix"
  IMATRIX="${IMATRIX}" "${ROOT}/scripts/quantize_weights.sh" Q4_K_M
fi

ls -lh "${ROOT}"/models/qwen3-1.7b-q4_k_m*.gguf "${IMATRIX}"