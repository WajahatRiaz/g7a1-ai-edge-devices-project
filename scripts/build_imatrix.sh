#!/usr/bin/env bash
# Build an importance matrix from project task text (for Q4_K_M + --imatrix quant).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SRC="${ROOT}/models/qwen3-1.7b-bf16.gguf"
IMATRIX="${ROOT}/models/qwen3-1.7b.imatrix.gguf"
CORPUS="${ROOT}/models/calibration/tool_chat_corpus.txt"
IMATRIX_BIN="${ROOT}/build/llama.cpp/bin/llama-imatrix"

if [[ ! -x "${IMATRIX_BIN}" ]]; then
  echo "Missing ${IMATRIX_BIN}. Run ./setup.sh first." >&2
  exit 1
fi
if [[ ! -f "${SRC}" ]]; then
  echo "Missing ${SRC}" >&2
  exit 1
fi

"${ROOT}/.venv/bin/python" "${ROOT}/scripts/build_imatrix_corpus.py"

echo "==> llama-imatrix (CPU; may take a while on Pi)"
"${IMATRIX_BIN}" \
  -m "${SRC}" \
  -f "${CORPUS}" \
  -o "${IMATRIX}" \
  -c 4096 \
  -t "$(nproc)"

ls -lh "${IMATRIX}" "${CORPUS}"
echo "Quantize with:"
echo "  IMATRIX=${IMATRIX} ./scripts/quantize_weights.sh Q4_K_M"