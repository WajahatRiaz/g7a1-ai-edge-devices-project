#!/usr/bin/env bash
# Week 2 Phase A: build FP16 and Q8_0 GGUFs (does not overwrite BF16 baseline).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Phase A: FP16 + Q8_0 artifacts"
"${ROOT}/scripts/convert_fp16.sh"
"${ROOT}/scripts/quantize_weights.sh" Q8_0

echo "==> Artifacts"
ls -lh "${ROOT}/models/qwen3-1.7b-bf16.gguf" \
  "${ROOT}/models/qwen3-1.7b-f16.gguf" \
  "${ROOT}/models/qwen3-1.7b-q8_0.gguf"

echo "==> Next: ./scripts/week2_b1_prompt_cache.sh"