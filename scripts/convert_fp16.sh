#!/usr/bin/env bash
# Convert Qwen3-1.7B to FP16 GGUF (Week 2 weight experiment; keeps BF16 baseline file).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HF_DIR="${ROOT}/models/hf/Qwen3-1.7B"
GGUF="${ROOT}/models/qwen3-1.7b-f16.gguf"

if [[ ! -d "${HF_DIR}" ]]; then
  echo "Missing ${HF_DIR}. Run ./scripts/download_and_convert_baseline.sh first." >&2
  exit 1
fi

"${ROOT}/scripts/ensure_convert_venv.sh"

echo "==> FP16 GGUF: ${GGUF}"
.venv-convert/bin/python third_party/llama.cpp/convert_hf_to_gguf.py \
  "${HF_DIR}" \
  --outfile "${GGUF}" \
  --outtype f16

ls -lh "${GGUF}"
echo "Serve: A1_CONFIG=configs/experiments/fp16_weights.yaml ./scripts/start_server.sh"