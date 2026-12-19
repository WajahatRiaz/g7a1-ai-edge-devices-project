#!/usr/bin/env bash
# Second quant tier + imatrix (manual pending items).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# run_task5b_imatrix.sh measures prebuilt files and sets all three flags.
if [[ "${SKIP_Q4_GENERIC:-}" == 1 && "${SKIP_IMATRIX_BUILD:-}" == 1 && "${SKIP_Q4_IMATRIX_QUANT:-}" == 1 ]]; then
  ls -lh models/qwen3-1.7b-q4_k_m*.gguf models/qwen3-1.7b.imatrix.gguf
  exit 0
fi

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
# Existing files are kept so recorded checksums stay valid. Move them away to rebuild,
# for example an imatrix made before the corpus was limited to the train split.
if [[ -s "$own" ]]; then echo "Keeping existing $own"; else ./scripts/build_imatrix.sh; fi
if [[ -s "$gen" ]]; then echo "Keeping existing $gen"; else ./scripts/build_imatrix.sh "$generic" "$gen"; fi

# Use one source for all comparisons. Keep the older BF16-derived Q4 file.
quantize() {
  local matrix="$2" out="models/qwen3-1.7b-q4_k_m_$1.gguf"
  shift 2
  if [[ -s "$out" ]]; then echo "Keeping existing $out"; return; fi
  IMATRIX="$matrix" ./scripts/quantize_weights.sh Q4_K_M "$src" \
    "$out" "$@"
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
