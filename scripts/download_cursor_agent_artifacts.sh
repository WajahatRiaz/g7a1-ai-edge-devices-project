#!/usr/bin/env bash
# Download Cloud Agent artifacts via Cursor API v1 (Basic auth: API key + empty password).
# Use on a machine that has CURSOR_API_KEY — laptop is fine; then scp to the Pi if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AGENT_ID="${AGENT_ID:-bc-b905653b-9560-505d-83bd-92ccdf453dcd}"
DEST="${DEST:-$ROOT/models}"
API_BASE="https://api.cursor.com/v1/agents/${AGENT_ID}"

key_file="${CURSOR_API_KEY_FILE:-$HOME/.config/cursor/api_key}"
if [[ -z "${CURSOR_API_KEY:-}" && -s "$key_file" ]]; then
  read -r CURSOR_API_KEY <"$key_file"
  export CURSOR_API_KEY
fi
if [[ -z "${CURSOR_API_KEY:-}" ]]; then
  echo "No Cursor API key. Create one: https://cursor.com/dashboard/integrations" >&2
  echo "Then either:" >&2
  echo "  export CURSOR_API_KEY='cursor_…'   # current shell only" >&2
  echo "  printf '%s\\n' 'cursor_…' > $key_file && chmod 600 $key_file" >&2
  exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required (sudo apt install jq)." >&2
  exit 1
fi

mkdir -p "$DEST"
auth=(-u "${CURSOR_API_KEY}:")

echo "==> Listing artifacts for agent ${AGENT_ID}"
list_json="$(curl -sf "${auth[@]}" "${API_BASE}/artifacts")"
count="$(echo "$list_json" | jq '.items | length')"
echo "    Found ${count} artifact(s)"
if [[ "$count" -eq 0 ]]; then
  echo "No artifacts. Confirm the Cloud run finished and published files under artifacts/." >&2
  exit 1
fi

echo "$list_json" | jq -r '.items[] | "\(.path)\t\(.sizeBytes)"'

download_one() {
  local rel="$1"
  local name
  name="$(basename "$rel")"
  local out="${DEST}/${name}"
  echo "==> Download ${rel} -> ${out}"
  local meta url
  meta="$(curl -sf -G "${auth[@]}" \
    --data-urlencode "path=${rel}" \
    "${API_BASE}/artifacts/download")"
  url="$(echo "$meta" | jq -r '.url')"
  [[ -n "$url" && "$url" != null ]] || {
    echo "No presigned url for ${rel}: ${meta}" >&2
    exit 1
  }
  curl -sfL -o "${out}.partial" "$url"
  mv "${out}.partial" "$out"
  ls -lh "$out"
}

# Download every .gguf; override with ARTIFACT_PATH=artifacts/foo.gguf for one file.
if [[ -n "${ARTIFACT_PATH:-}" ]]; then
  download_one "$ARTIFACT_PATH"
else
  while IFS= read -r rel; do
    [[ -n "$rel" ]] || continue
    download_one "$rel"
  done < <(echo "$list_json" | jq -r '.items[].path | select(test("\\.gguf$"))')
fi

echo ""
echo "Done. On the Pi, if you only have the imatrix file, quantize then measure:"
echo "  IMATRIX=models/qwen3-1.7b.imatrix.gguf ./scripts/quantize_weights.sh Q4_K_M \\"
echo "    models/qwen3-1.7b-f16.gguf models/qwen3-1.7b-q4_k_m_imatrix.gguf"
echo "  ./scripts/week2_run_experiment.sh configs/experiments/q4_k_m_imatrix.yaml"