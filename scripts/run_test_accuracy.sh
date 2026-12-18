#!/usr/bin/env bash
# Score the full held-out test split on this Pi for a given stack YAML.
# Long — run overnight or one task at a time with --task-id / --limit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi

CONFIG="${CONFIG:-${A1_CONFIG:-configs/baseline.yaml}}"
if [[ "${CONFIG}" != /* ]]; then
  CONFIG="${ROOT}/${CONFIG}"
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "Config not found: ${CONFIG}" >&2
  exit 1
fi

REL="${CONFIG#${ROOT}/}"
HARNESS=(./scripts/run_harness.sh --config "${REL}" --split test)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "Missing value for --config" >&2; exit 2; }
      if [[ "$2" = /* ]]; then
        REL="${2#${ROOT}/}"
      else
        REL="$2"
      fi
      HARNESS=(./scripts/run_harness.sh --config "${REL}" --split test)
      shift 2
      ;;
    *)
      HARNESS+=("$1")
      shift
      ;;
  esac
done

exec "${ROOT}/scripts/sample_device.sh" -- "${HARNESS[@]}"