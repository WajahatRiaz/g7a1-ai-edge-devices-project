#!/usr/bin/env bash
# Start llama-server with the Web UI for interactive chat in a browser.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SERVER="${ROOT}/build/llama.cpp/bin/llama-server"
if [[ ! -x "${SERVER}" ]]; then
  echo "Missing ${SERVER}. Run ./setup.sh first." >&2
  exit 1
fi

A1_CONFIG="${A1_CONFIG:-${CONFIG:-${ROOT}/configs/baseline.yaml}}"
NPROC="$(nproc)"

if [[ -f "${A1_CONFIG}" && -x "${ROOT}/.venv/bin/python" ]]; then
  # shellcheck disable=SC1090
  eval "$("${ROOT}/.venv/bin/python" "${ROOT}/scripts/read_server_config.py" "${A1_CONFIG}")"
fi

BF16="${ROOT}/models/qwen3-1.7b-bf16.gguf"
Q8="${ROOT}/models/qwen3-1.7b-q8_0.gguf"
if [[ -n "${MODEL:-}" ]]; then
  GGUF="${MODEL}"
elif [[ -n "${A1_GGUF:-}" ]]; then
  if [[ ! -f "${A1_GGUF}" ]]; then
    echo "GGUF from ${A1_CONFIG} not found: ${A1_GGUF}" >&2
    echo "Build it (e.g. convert_fp16.sh or quantize_weights.sh) or set MODEL=..." >&2
    exit 1
  fi
  GGUF="${A1_GGUF}"
elif [[ -f "${BF16}" ]]; then
  GGUF="${BF16}"
elif [[ -f "${Q8}" ]]; then
  GGUF="${Q8}"
else
  echo "No GGUF found. Set MODEL=path/to/model.gguf or run:" >&2
  echo "  ./scripts/download_and_convert_baseline.sh" >&2
  exit 1
fi

HOST="${HOST:-${A1_HOST:-127.0.0.1}}"
PORT="${PORT:-${A1_PORT:-8080}}"
CTX="${CTX:-${A1_CTX:-16384}}"
CTX_MAX="${CTX_MAX:-${A1_CTX_MAX:-16384}}"
if (( CTX > CTX_MAX )); then
  echo "CTX=${CTX} exceeds cap CTX_MAX=${CTX_MAX}. Course A1 baseline is 16k; 32k does not fit 8 GB." >&2
  exit 1
fi
THREADS="${THREADS:-${A1_THREADS:-2}}"
THREADS_BATCH="${THREADS_BATCH:-${NPROC}}"
PARALLEL="${PARALLEL:-${A1_PARALLEL:-1}}"

if [[ -z "${SERVER_TIMEOUT:-}" && -f "${A1_CONFIG}" && -x "${ROOT}/.venv/bin/python" ]]; then
  SERVER_TIMEOUT="$("${ROOT}/.venv/bin/python" - "${A1_CONFIG}" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
srv = (cfg.get("server") or {}).get("read_write_timeout_s")
cli = (cfg.get("client") or {}).get("timeout_s")
print(srv if srv is not None else (cli if cli is not None else 86400))
PY
)"
fi
SERVER_TIMEOUT="${SERVER_TIMEOUT:-${LLAMA_ARG_TIMEOUT:-86400}}"
export LLAMA_ARG_TIMEOUT="${SERVER_TIMEOUT}"

export LD_LIBRARY_PATH="${ROOT}/build/llama.cpp/bin:${LD_LIBRARY_PATH:-}"

CACHE_EXTRA=()
if [[ -n "${A1_CACHE_TYPE_K:-}" ]]; then
  CACHE_EXTRA+=(--cache-type-k "${A1_CACHE_TYPE_K}")
fi
if [[ -n "${A1_CACHE_TYPE_V:-}" ]]; then
  CACHE_EXTRA+=(--cache-type-v "${A1_CACHE_TYPE_V}")
fi

echo "Config:  ${A1_CONFIG}"
echo "Model:   ${GGUF}"
echo "Listen:  http://${HOST}:${PORT}/"
echo "CTX=${CTX} parallel=${PARALLEL} threads=${THREADS} threads_batch=${THREADS_BATCH}"
if [[ ${#CACHE_EXTRA[@]} -gt 0 ]]; then
  echo "KV cache: ${A1_CACHE_TYPE_K:-default} / ${A1_CACHE_TYPE_V:-default}"
fi
echo "Timeout: ${SERVER_TIMEOUT}s (llama-server --timeout; see YAML)"
echo "Stop:    pkill -f llama-server"
# final_runs.py passes the pin list as A1_CPU_LIST.
TASKSET_CPUS="${TASKSET_CPUS:-${A1_CPU_LIST:-}}"
if [[ -n "${TASKSET_CPUS:-}" ]]; then
  echo "CPU pin: taskset -c ${TASKSET_CPUS}"
fi
SERVER_ARGS=(
  -m "${GGUF}"
  -c "${CTX}"
  --timeout "${SERVER_TIMEOUT}"
  --jinja
  -t "${THREADS}"
  -tb "${THREADS_BATCH}"
  -np "${PARALLEL}"
  --host "${HOST}"
  --port "${PORT}"
  "${CACHE_EXTRA[@]}"
)
if [[ "${A1_WEBUI:-1}" == "0" ]]; then
  SERVER_ARGS+=(--no-webui)
  echo "Web UI:  disabled (use the live dashboard)"
else
  SERVER_ARGS+=(--webui)
fi
if [[ "${A1_LLAMA_CONNECT:-0}" == "1" ]]; then
  SERVER_ARGS+=(--connect)
  if [[ -n "${A1_LLAMA_CONNECT_CODE:-}" ]]; then
    SERVER_ARGS+=(--connect-code "${A1_LLAMA_CONNECT_CODE}")
  fi
  echo "llama-connect: enabled (code printed in server log when tunnel is up)"
fi
if [[ -n "${TASKSET_CPUS:-}" ]]; then
  exec taskset -c "${TASKSET_CPUS}" "${SERVER}" "${SERVER_ARGS[@]}"
fi
exec "${SERVER}" "${SERVER_ARGS[@]}"
