#!/usr/bin/env bash
# Second quant tier + imatrix (manual pending items).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

src=models/qwen3-1.7b-f16.gguf
if [[ ! -s "$src" ]]; then
  ./scripts/convert_fp16.sh
fi
export IMATRIX_SOURCE="$src"
if [[ ! -s models/qwen3-1.7b-q4_k_m.gguf ]]; then
  IMATRIX="" ./scripts/quantize_weights.sh Q4_K_M
fi
mkdir -p models/calibration
generic="${1:-models/calibration/wikitext-2-raw/wiki.train.raw}"
if [[ "$#" -eq 0 && ! -s "$generic" ]]; then
  (cd models/calibration && sh "$ROOT/third_party/llama.cpp/scripts/get-wikitext-2.sh")
fi
[[ -s "$generic" ]] || { echo "Missing generic calibration text: $generic" >&2; exit 1; }

own=models/qwen3-1.7b.imatrix.gguf
gen=models/qwen3-1.7b-generic.imatrix.gguf
./scripts/build_imatrix.sh
./scripts/build_imatrix.sh "$generic" "$gen"

# Use one source for all comparisons. Keep the older BF16-derived Q4 file.
quantize() {
  local label="$1" matrix="$2"
  shift 2
  IMATRIX="$matrix" ./scripts/quantize_weights.sh Q4_K_M "$src" \
    "models/qwen3-1.7b-q4_k_m_$label.gguf" "$@"
}
quantize plain ""
quantize imatrix "$own"
quantize generic "$gen"

# Qwen3-1.7B has 28 layers. llama-quantize takes the first matching regex.
edges=(--tensor-type '^blk[.](0|1|26|27)[.]=q8_0')
sensitive=(--output-tensor-type q8_0 --token-embedding-type q8_0
           --tensor-type attn_v=q8_0 --tensor-type ffn_down=q6_k)
quantize mixed_a "$own" "${sensitive[@]}"
quantize mixed_b "$own" "${edges[@]}"
quantize mixed_c "$own" "${edges[@]}" "${sensitive[@]}"
