#!/usr/bin/env bash
# Quantize the BF16 baseline GGUF to a separate file (Week 2; baseline BF16 untouched).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QUANT="${1:-Q8_0}"
SRC="${2:-${ROOT}/models/qwen3-1.7b-bf16.gguf}"
QUANTIZER="${ROOT}/build/llama.cpp/bin/llama-quantize"
slug="$(echo "${QUANT}" | tr '[:upper:]' '[:lower:]')"
OUT="${3:-${ROOT}/models/qwen3-1.7b-${slug}.gguf}"

if [[ ! -x "${QUANTIZER}" ]]; then
  echo "Missing ${QUANTIZER}. Run ./setup.sh first." >&2
  exit 1
fi
if [[ ! -f "${SRC}" ]]; then
  echo "Missing source GGUF: ${SRC}" >&2
  exit 1
fi

echo "==> ${SRC} -> ${OUT} (${QUANT})"
"${QUANTIZER}" "${SRC}" "${OUT}" "${QUANT}"
ls -lh "${OUT}"
echo "Example: A1_CONFIG=configs/experiments/weight_q8_0.yaml ./scripts/start_server.sh"