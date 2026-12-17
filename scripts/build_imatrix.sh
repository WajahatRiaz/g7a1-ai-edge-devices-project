#!/usr/bin/env bash
# Build an importance matrix from project task text (for Q4_K_M + --imatrix quant).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SRC="${IMATRIX_SOURCE:-models/qwen3-1.7b-f16.gguf}"
if [[ -z "${IMATRIX_SOURCE:-}" && ! -f "$SRC" ]]; then
  SRC=models/qwen3-1.7b-bf16.gguf
fi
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

if [[ "$#" -eq 2 ]]; then
  CORPUS="$1"
  IMATRIX="$2"
elif [[ "$#" -eq 0 ]]; then
  "${ROOT}/.venv/bin/python" "${ROOT}/scripts/build_imatrix_corpus.py"
else
  echo "Usage: $0 [input-text output-imatrix]" >&2
  exit 2
fi

echo "==> llama-imatrix (CPU; may take a while on Pi)"
"${IMATRIX_BIN}" \
  -m "${SRC}" \
  -f "${CORPUS}" \
  -o "${IMATRIX}.partial" --output-format gguf \
  -c 512 --chunks "${IMATRIX_CHUNKS:-128}" \
  -t "$(nproc)"

mv -- "$IMATRIX.partial" "$IMATRIX"
sha256sum "$SRC" "$CORPUS" "$IMATRIX" > "$IMATRIX.sha256"
