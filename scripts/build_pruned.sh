#!/usr/bin/env bash
# Run with bash on the host. Use the same source and quantization as the Q8 control.
set -euo pipefail
cd "$(dirname "$0")/.."
drop="${1:-2}"
case "$drop" in 2|3|4) ;; *) echo "Choose 2, 3 or 4 blocks" >&2; exit 2 ;; esac
./scripts/ensure_convert_venv.sh
suffix=""
extra=()
if [[ "${2:-}" == --recover ]]; then
  suffix="-recovered"
  extra=(--recover)
fi
checkpoint="models/hf/Qwen3-1.7B-drop$drop$suffix"
if [[ ! -f "$checkpoint/importance.json" ]]; then
  .venv/bin/python scripts/build_imatrix_corpus.py
  .venv-convert/bin/python scripts/prune_layers.py --drop "$drop" --device "${PRUNE_DEVICE:-cpu}" "${extra[@]}"
fi
base="models/qwen3-1.7b-drop$drop$suffix"
.venv-convert/bin/python third_party/llama.cpp/convert_hf_to_gguf.py \
  "$checkpoint" --outfile "$base-bf16.gguf" --outtype bf16
IMATRIX="" ./scripts/quantize_weights.sh Q8_0 "$base-bf16.gguf" "$base-q8_0.gguf"
