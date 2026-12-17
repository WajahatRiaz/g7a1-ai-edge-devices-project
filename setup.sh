#!/usr/bin/env bash
# Initialize the llama.cpp and gorilla submodules, install Python dependencies,
# and build the llama.cpp tools used by the baseline (server, quantize, imatrix).
#
# Optional: DOWNLOAD_MODEL=1 ./setup.sh
#   also downloads Qwen3-1.7B and converts models/qwen3-1.7b-bf16.gguf
#   (multi-GB; uses curl resume for the large safetensors shard).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
DOWNLOAD_MODEL="${DOWNLOAD_MODEL:-0}"

if [[ ! -f third_party/llama.cpp/CMakeLists.txt \
   || ! -f third_party/gorilla/berkeley-function-call-leaderboard/pyproject.toml ]]; then
  git submodule update --init --depth 1
fi
if [[ ! -f third_party/gorilla/berkeley-function-call-leaderboard/pyproject.toml ]]; then
  git submodule deinit -f third_party/gorilla 2>/dev/null || true
  rm -rf third_party/gorilla
  git submodule update --init --depth 1 third_party/gorilla
fi

missing=()
command -v git >/dev/null 2>&1 || missing+=(git)
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v g++ >/dev/null 2>&1 || missing+=(build-essential)
command -v pkg-config >/dev/null 2>&1 || missing+=(pkg-config)
if ! pkg-config --exists libcurl 2>/dev/null; then
  missing+=(libcurl4-openssl-dev)
fi
if ! python3 -c 'import venv' >/dev/null 2>&1; then
  missing+=(python3-venv python3-dev)
fi

if ((${#missing[@]})); then
  if ! sudo -n true 2>/dev/null; then
    printf 'Install these packages, then rerun ./setup.sh:\n  sudo apt-get install -y %s\n' "${missing[*]}"
    exit 1
  fi
  sudo apt-get update
  sudo apt-get install -y "${missing[@]}"
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# BFCL backends and the local harness package are imported via .pth entries
# so we avoid the full bfcl-eval dependency tree (torch, cloud SDKs, etc.).
BFCL_PATH="${ROOT}/third_party/gorilla/berkeley-function-call-leaderboard"
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
echo "${BFCL_PATH}" > "${SITE_PACKAGES}/a1_bfcl.pth"
echo "${ROOT}/src" > "${SITE_PACKAGES}/a1_agent_src.pth"

# One file serves the agent and the BFCL checker. Cap the TradingBot filler
# lists there so long-context dumps stay near the lengths in the manual.
python - "${BFCL_PATH}/bfcl_eval/eval_checker/multi_turn_eval/func_source_code/long_context.py" <<'PY'
import sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
marker = "MA_5_EXTENSION = MA_5_EXTENSION[:500]"
if marker not in text:
    if not text.endswith("\n"):
        text += "\n"
    text += (
        "MA_5_EXTENSION = MA_5_EXTENSION[:500]\n"
        "MA_20_EXTENSION = MA_20_EXTENSION[:500]\n"
        "WATCH_LIST_EXTENSION = WATCH_LIST_EXTENSION[:500]\n"
        "TRANSACTION_HISTORY_EXTENSION = TRANSACTION_HISTORY_EXTENSION[:100]\n"
    )
    path.write_text(text)
    print("capped TradingBot long-context filler:", path)
else:
    print("TradingBot filler cap already present")
PY

python - <<'PY'
import bfcl_eval
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.trading_bot import TradingBot
from a1_agent.schemas import load_bfcl_tool_docs
print("bfcl_eval OK:", bfcl_eval.__file__)
print("TradingBot OK:", TradingBot)
print("tools:", len(load_bfcl_tool_docs(["TradingBot", "MessageAPI"])))
PY

cmake -S third_party/llama.cpp -B build/llama.cpp \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_OPENSSL=ON

cmake --build build/llama.cpp -j "$(nproc)" \
  --target llama-server llama-cli llama-quantize llama-imatrix llama-bench

echo "llama-server: ${ROOT}/build/llama.cpp/bin/llama-server"
echo "Python env:  ${ROOT}/.venv"

if [[ "${DOWNLOAD_MODEL}" == "1" ]]; then
  echo "==> DOWNLOAD_MODEL=1: converter venv + model fetch"
  "${ROOT}/scripts/ensure_convert_venv.sh"
  "${ROOT}/scripts/download_and_convert_baseline.sh"
else
  echo "Model weights were not downloaded."
  echo "When ready (multi-GB, resume-safe):"
  echo "  ./scripts/download_and_convert_baseline.sh"
  echo "  (creates .venv-convert with torch/transformers only if needed)"
  echo "Or rerun setup with weights included:"
  echo "  DOWNLOAD_MODEL=1 ./setup.sh"
fi
