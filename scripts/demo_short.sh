#!/usr/bin/env bash
# Quick pipeline smoke test: same path as demo.sh but one short tool turn (~1–3 min on Pi).
#
#   ./scripts/demo_short.sh
#   ./scripts/demo_short.sh --full-export   # also merge docs/data/dashboard.json (slow)
#
# Overrides (optional):
#   A1_DEMO_TASK=demo_smoke_tool_call
#   A1_CONFIG=configs/experiments/q8_prompt_cache_demo_short.yaml
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export A1_CONFIG="${A1_CONFIG:-configs/experiments/q8_prompt_cache_demo_short.yaml}"
export A1_DEMO_TASK="${A1_DEMO_TASK:-demo_smoke_tool_call}"
export A1_DEMO_TASKS_FILE="${A1_DEMO_TASKS_FILE:-data/tasks/demo_short.jsonl}"
export A1_DEMO_LOG="${A1_DEMO_LOG:-${ROOT}/results/baseline/viva_demo_short.log}"
export A1_DEMO_STATE="${A1_DEMO_STATE:-${ROOT}/results/baseline/viva_demo_short_last_history_id}"
export A1_DEMO_QUICK=1
export A1_DEMO_PURGE_RE="${A1_DEMO_PURGE_RE:-demo_short|demo_smoke_tool_call|scripts/demo_short\\.sh}"

DEMO_ARGS=(--leave-server)
FULL_EXPORT=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full-export) FULL_EXPORT=true; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      echo "  --full-export   run dashboard export like demo.sh (default: skip)"
      exit 0
      ;;
    *)
      DEMO_ARGS+=("$1")
      shift
      ;;
  esac
done
if [[ "${FULL_EXPORT}" != true ]]; then
  DEMO_ARGS=(--no-export "${DEMO_ARGS[@]}")
fi

exec "${ROOT}/scripts/demo.sh" "${DEMO_ARGS[@]}"