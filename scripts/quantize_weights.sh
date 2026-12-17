#!/usr/bin/env bash
# Quantize the BF16 baseline GGUF to a separate file (Week 2; baseline BF16 untouched).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QUANT="${1:-Q8_0}"
SRC="${2:-${ROOT}/models/qwen3-1.7b-bf16.gguf}"
QUANTIZER="${ROOT}/build/llama.cpp/bin/llama-quantize"
slug="$(echo "${QUANT}" | tr '[:upper:]' '[:lower:]')"
IMATRIX="${IMATRIX:-}"
if [[ -n "${IMATRIX}" ]]; then
  slug="${slug}_imatrix"
fi
OUT="${3:-${ROOT}/models/qwen3-1.7b-${slug}.gguf}"

if [[ ! -x "${QUANTIZER}" ]]; then
  echo "Missing ${QUANTIZER}. Run ./setup.sh first." >&2
  exit 1
fi
if [[ ! -f "${SRC}" ]]; then
  echo "Missing source GGUF: ${SRC}" >&2
  exit 1
fi

EXTRA=()
if [[ -n "${IMATRIX}" ]]; then
  if [[ ! -f "${IMATRIX}" ]]; then
    echo "Missing imatrix: ${IMATRIX}" >&2
    exit 1
  fi
  EXTRA=(--imatrix "${IMATRIX}")
fi

if [[ "$#" -gt 3 ]]; then
  EXTRA+=("${@:4}")
fi
echo "==> ${SRC} -> ${OUT} (${QUANT})"
temporary="$OUT.partial.$$"
"$QUANTIZER" "${EXTRA[@]}" "$SRC" "$temporary" "$QUANT"
mv -- "$temporary" "$OUT"
sha256sum "$OUT" > "$OUT.sha256"
stat -c '%n %s bytes' "$OUT"
ls -lh "${OUT}"
echo "Example: A1_CONFIG=configs/experiments/weight_q8_0.yaml ./scripts/start_server.sh"
