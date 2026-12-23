#!/usr/bin/env bash
# Viva demo: Q8 + prompt cache, demo_viva_goog_watch, device trace, dashboard export.
#
# Each run:
#   - stops llama-server
#   - removes prior demo harness output and history folders from past demo.sh runs
#   - starts a fresh server, runs the instrumented harness, exports dashboard.json
#
# Usage:
#   ./scripts/demo.sh              # full run (default)
#   ./scripts/demo.sh --no-export  # harness only, skip dashboard merge
#   ./scripts/demo.sh --git-push   # commit/push docs/data/dashboard.json after export
#   ./scripts/demo.sh --leave-server   # do not pkill llama-server when finished
#   A1_DEMO_REMOTE=0 ./scripts/demo.sh # same LAN: print http://pi-ip:8080 for laptop browser
#
# Pi on another network: use Connect → Screen sharing → browser ON the Pi at 127.0.0.1:8080.
# Remote shell links open on your laptop; LAN URLs do not reach the Pi over the internet.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${A1_CONFIG:-configs/experiments/q8_prompt_cache.yaml}"
TASKS="${A1_DEMO_TASKS_FILE:-data/tasks/demo_live.jsonl}"
TASK_ID="${A1_DEMO_TASK:-demo_viva_goog_watch}"
PURGE_RE="${A1_DEMO_PURGE_RE:-demo_live|demo_viva_goog_watch|scripts/demo\\.sh}"
PORT="${PORT:-8080}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}}"
export A1_DEMO_REMOTE="${A1_DEMO_REMOTE:-1}"
DEMO_LAN_URL=""
DEVICE_INTERVAL="${A1_DEMO_DEVICE_INTERVAL_S:-5}"
LIVE_METRICS_INTERVAL="${A1_DEMO_LIVE_METRICS_INTERVAL_S:-5}"
LOG="${A1_DEMO_LOG:-${ROOT}/results/baseline/viva_demo.log}"
STATE="${A1_DEMO_STATE:-${ROOT}/results/baseline/viva_demo_last_history_id}"

RUN_EXPORT=true
GIT_PUSH=false
LEAVE_SERVER=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-export) RUN_EXPORT=false; shift ;;
    --git-push) GIT_PUSH=true; shift ;;
    --leave-server) LEAVE_SERVER=true; shift ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"

purge_prior_demo_runs() {
  echo "==> Removing prior demo harness output"
  rm -rf "${ROOT}/results/baseline/demo_live"

  if [[ -f "${STATE}" ]]; then
    local prev
    prev="$(tr -d '[:space:]' < "${STATE}")"
    if [[ -n "${prev}" && -d "${ROOT}/results/baseline/history/${prev}" ]]; then
      echo "==> Removing prior demo history ${prev}"
      rm -rf "${ROOT}/results/baseline/history/${prev}"
    fi
  fi

  local hist="${ROOT}/results/baseline/history"
  if [[ -d "${hist}" ]]; then
    local dir meta
    for dir in "${hist}"/*/; do
      [[ -d "${dir}" ]] || continue
      meta="${dir}meta.json"
      [[ -f "${meta}" ]] || continue
      if grep -qE "${PURGE_RE}" "${meta}" 2>/dev/null; then
        echo "==> Removing demo history $(basename "${dir%/}")"
        rm -rf "${dir}"
      fi
    done
  fi
}

stop_server() {
  pkill -f '[l]lama-server' 2>/dev/null || true
  sleep 2
}

demo_remote_session() {
  [[ "${A1_DEMO_REMOTE}" == "1" ]]
}

setup_demo_web_ui() {
  # Different network / Connect remote shell: browser must run on the Pi (screen sharing).
  if demo_remote_session; then
    export HOST="${HOST:-127.0.0.1}"
    return
  fi
  if [[ "${A1_DEMO_LAN_UI:-1}" != "0" ]]; then
    export HOST="${HOST:-0.0.0.0}"
    local lan_ip
    lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    if [[ -n "${lan_ip}" ]]; then
      DEMO_LAN_URL="http://${lan_ip}:${PORT}/"
    fi
  fi
}

print_browser_links() {
  local note="${1:-}"
  local line="══════════════════════════════════════════════════════════════"
  local pi_ui="http://127.0.0.1:${PORT}/"
  local dash="file://${ROOT}/docs/index.html"
  echo ""
  echo "${line}"
  echo "  LIVE DEMO — Web UI"
  if demo_remote_session; then
    echo "  Headless Pi    No desktop/Screen sharing — Web UI is not on your laptop."
    echo "  Viva surface   This terminal: live tok/s + power every 5s, final DEMO RUN METRICS."
    echo "  Web UI         Server still on ${pi_ui} on the Pi (harness uses it; you need not open it)."
    echo "  Remote chat    Optional: A1_LLAMA_CONNECT=1 after installing llama-connect (see README)."
    echo "  Dashboard      charts: reference block below + docs/data/dashboard.json (export at end)."
  elif [[ -n "${DEMO_LAN_URL}" ]]; then
    echo "  Web UI (LAN)   ${DEMO_LAN_URL}  (laptop on same Wi‑Fi as Pi)"
    echo "  Web UI (Pi)    ${pi_ui}"
    echo "  Dashboard      ${dash}"
  else
    echo "  Web UI         ${pi_ui}"
    echo "  Dashboard      ${dash}"
  fi
  if [[ -n "${note}" ]]; then
    echo "  ${note}"
  fi
  echo "${line}"
  echo ""
}

wait_health() {
  local i
  for i in $(seq 1 120); do
    if curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null 2>&1; then
      echo "==> Server healthy (${BASE_URL}/health) after ~$((i * 2))s"
      return 0
    fi
    if (( i == 1 || i % 5 == 0 )); then
      echo "==> Loading model (${i}/120, ~$((i * 2))s) — Web UI: ${BASE_URL}/"
    fi
    sleep 2
  done
  echo "FATAL: server not healthy at ${BASE_URL}" >&2
  echo "       tail results/baseline/llama-server.log" >&2
  return 1
}

mkdir -p "${ROOT}/results/baseline"
{
  echo ""
  echo "======== viva demo $(date -Is) ========"
} >>"${LOG}"

purge_prior_demo_runs
stop_server
setup_demo_web_ui

echo "==> Starting final stack (Q8 + prompt cache, Web UI)"
export A1_CONFIG="${CONFIG}"
export TASKSET_CPUS="${TASKSET_CPUS:-0-3}"
export THREADS="${THREADS:-4}"
export THREADS_BATCH="${THREADS_BATCH:-4}"
./scripts/start_server.sh >>"${ROOT}/results/baseline/llama-server.log" 2>&1 &
SERVER_PID=$!
echo "==> llama-server pid ${SERVER_PID}"
print_browser_links "Model loading — charts below after /health is OK"

wait_health

DASH_URI="file://${ROOT}/docs/index.html"
python -u "${ROOT}/scripts/demo_summary.py" server \
  --config "${CONFIG}" \
  --base-url "${BASE_URL}" \
  --lan-url "${DEMO_LAN_URL}" \
  --dashboard-uri "${DASH_URI}" \
  --tasks-file "${TASKS}" \
  --task-id "${TASK_ID}"
python -u "${ROOT}/scripts/demo_summary.py" reference \
  --config "${CONFIG}"
if [[ -n "${A1_DEMO_QUICK:-}" ]]; then
  echo "==> Quick harness (~1–3 min on Pi); live metrics every ${LIVE_METRICS_INTERVAL}s below."
else
  echo "==> Harness next (~5–15 min on Pi); live metrics every ${LIVE_METRICS_INTERVAL}s below."
fi

HARNESS=(
  ./scripts/run_harness.sh
  --config "${CONFIG}"
  --split demo_live
  --tasks-file "${TASKS}"
  --task-id "${TASK_ID}"
  --no-long-context
)

echo "==> Harness: ${TASK_ID} (device sample ${DEVICE_INTERVAL}s, live print ${LIVE_METRICS_INTERVAL}s)"
export A1_DEMO_MARK_RUN=1
MARKER="${ROOT}/results/baseline/viva_demo_active.json"
PID_FILE="${ROOT}/results/baseline/viva_demo_wrap.pid"
rm -f "${MARKER}" "${PID_FILE}"
set +e
python -u "${ROOT}/scripts/sample_device.py" wrap --interval "${DEVICE_INTERVAL}" -- "${HARNESS[@]}" \
  2>&1 | stdbuf -oL tee -a "${LOG}" &
HARNESS_PID=$!
python -u "${ROOT}/scripts/demo_summary.py" live \
  --interval "${LIVE_METRICS_INTERVAL}" \
  --pid-file "${PID_FILE}" \
  --marker "${MARKER}" \
  --server-log "${ROOT}/results/baseline/llama-server.log" \
  --harness-log "${LOG}" \
  --tasks-file "${TASKS}" \
  --task-id "${TASK_ID}"
wait "${HARNESS_PID}"
HARNESS_RC=$?
set -e
unset A1_DEMO_MARK_RUN

latest=""
if [[ -d "${ROOT}/results/baseline/history" ]]; then
  latest="$(find "${ROOT}/results/baseline/history" -mindepth 1 -maxdepth 1 -type d \
    -printf '%T@ %f\n' 2>/dev/null | sort -n | tail -1 | awk '{print $2}')"
fi
if [[ -n "${latest}" ]]; then
  echo "${latest}" >"${STATE}"
  echo "==> Archived history id: ${latest}"
  echo "==> Session JSON: results/baseline/history/${latest}/demo_live/${TASK_ID}.json"
  python -u "${ROOT}/scripts/demo_summary.py" results \
    --history-dir "results/baseline/history/${latest}" \
    --tasks-file "${TASKS}" \
    --task-id "${TASK_ID}"
fi

if [[ "${RUN_EXPORT}" == true ]]; then
  echo "==> Exporting docs/data/dashboard.json"
  if [[ "${GIT_PUSH}" == true ]]; then
    CONFIG="${CONFIG}" ./scripts/run_baseline.sh --only export --git-push
  else
    CONFIG="${CONFIG}" ./scripts/run_baseline.sh --only export --no-git-push
  fi
fi
if [[ "${LEAVE_SERVER}" != true ]]; then
  stop_server
  if [[ "${RUN_EXPORT}" == true ]]; then
    python -u "${ROOT}/scripts/demo_summary.py" server \
      --config "${CONFIG}" \
      --base-url "${BASE_URL}" \
      --lan-url "${DEMO_LAN_URL}" \
      --dashboard-uri "${DASH_URI}" \
      --tasks-file "${TASKS}" \
      --task-id "${TASK_ID}"
  fi
else
  python -u "${ROOT}/scripts/demo_summary.py" server \
    --config "${CONFIG}" \
    --base-url "${BASE_URL}" \
    --lan-url "${DEMO_LAN_URL}" \
    --dashboard-uri "${DASH_URI}" \
    --tasks-file "${TASKS}" \
    --task-id "${TASK_ID}"
  echo "==> Server pid ${SERVER_PID}"
fi

echo "==> Demo finished harness_rc=${HARNESS_RC} $(date -Is)"
if [[ "${HARNESS_RC}" -ne 0 ]]; then
  exit "${HARNESS_RC}"
fi