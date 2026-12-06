#!/usr/bin/env bash
# Second quant tier + imatrix (manual pending items).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Q4_K_M (generic quant)"
"${ROOT}/scripts/quantize_weights.sh" Q4_K_M

echo "==> Importance matrix from project task text"
"${ROOT}/scripts/build_imatrix.sh"

echo "==> Q4_K_M with imatrix"
IMATRIX="${ROOT}/models/qwen3-1.7b.imatrix.gguf" \
  "${ROOT}/scripts/quantize_weights.sh" Q4_K_M

ls -lh "${ROOT}"/models/qwen3-1.7b-q4_k_m*.gguf "${ROOT}/models/qwen3-1.7b.imatrix.gguf"