#!/usr/bin/env bash
# Week 2 course experiments: one config at a time — restart llama-server, then measure.
#
#   ./scripts/run_week2.sh                    # all experiments in order
#   ./scripts/run_week2.sh --only prompt_cache
#   WEEK2_SKIP_CONFIRM=1 ./scripts/run_week2.sh --only fp16_weights
#
# Before weight/KV experiments, build artifacts:
#   ./scripts/convert_fp16.sh
#   ./scripts/quantize_weights.sh Q8_0
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage: ./scripts/run_week2.sh [options]

Runs characterize + session + export for each Week 2 experiment YAML.
You must restart llama-server with the matching A1_CONFIG before each step
(unless WEEK2_SKIP_CONFIRM=1 and the server is already on that stack).

Options:
  --only NAME     Run one experiment (prompt_cache | fp16_weights | weight_q8_0 | kv_q8_0)
  --no-session    Characterize + export only
  --no-characterize
  --no-export
  -h, --help
EOF
}

declare -A CFG_BY_NAME=(
  [prompt_cache]="configs/experiments/prompt_cache.yaml"
  [fp16_weights]="configs/experiments/fp16_weights.yaml"
  [weight_q8_0]="configs/experiments/weight_q8_0.yaml"
  [kv_q8_0]="configs/experiments/kv_q8_0.yaml"
)
ORDER=(prompt_cache fp16_weights weight_q8_0 kv_q8_0)

ONLY=""
RUN_SESSION=1
RUN_CHARACTERIZE=1
RUN_EXPORT=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      [[ $# -ge 2 ]] || { echo "Missing value for --only" >&2; exit 2; }
      ONLY="$2"
      shift 2
      ;;
    --no-session) RUN_SESSION=0; shift ;;
    --no-characterize) RUN_CHARACTERIZE=0; shift ;;
    --no-export) RUN_EXPORT=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

pick=()
if [[ -n "${ONLY}" ]]; then
  cfg="${CFG_BY_NAME[${ONLY}]:-}"
  if [[ -z "${cfg}" ]]; then
    echo "Unknown experiment: ${ONLY}" >&2
    exit 2
  fi
  pick=("${cfg}")
else
  for name in "${ORDER[@]}"; do
    pick+=("${CFG_BY_NAME[${name}]}")
  done
fi

for rel in "${pick[@]}"; do
  cfg="${ROOT}/${rel}"
  if [[ ! -f "${cfg}" ]]; then
    echo "Missing config: ${cfg}" >&2
    exit 1
  fi
  echo ""
  echo "========================================"
  echo "Week 2 experiment: ${rel}"
  echo "  pkill -f llama-server || true"
  echo "  A1_CONFIG=${rel} ./scripts/start_server.sh"
  echo "Then this script runs: ./scripts/run_baseline.sh --config ${rel}"
  echo "========================================"
  if [[ -z "${WEEK2_SKIP_CONFIRM:-}" ]]; then
    read -r -p "Press Enter when llama-server is up with that stack..."
  fi
  if [[ "${RUN_SESSION}" -eq 0 && "${RUN_CHARACTERIZE}" -eq 0 && "${RUN_EXPORT}" -eq 0 ]]; then
    echo "Nothing to run (all steps disabled)." >&2
    exit 2
  fi
  rb=(./scripts/run_baseline.sh --config "${rel}")
  if [[ "${RUN_SESSION}" -eq 1 && "${RUN_CHARACTERIZE}" -eq 1 && "${RUN_EXPORT}" -eq 1 ]]; then
    :
  else
    [[ "${RUN_SESSION}" -eq 1 ]] && rb+=(--only session)
    [[ "${RUN_CHARACTERIZE}" -eq 1 ]] && rb+=(--only characterize)
    [[ "${RUN_EXPORT}" -eq 1 ]] && rb+=(--only export)
  fi
  "${rb[@]}"
done

echo "Week 2 batch finished. Refresh dashboard: ./scripts/run_baseline.sh --only export"