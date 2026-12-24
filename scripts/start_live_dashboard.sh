#!/usr/bin/env bash
# Live demo: Fine-tuned Q4 + filter + checker (22 Dec) with chat and Pi metrics.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export A1_DASHBOARD_HOST="${A1_DASHBOARD_HOST:-0.0.0.0}"
export A1_DASHBOARD_PORT="${A1_DASHBOARD_PORT:-8090}"

echo "==> Live dashboard for Fine-tuned Q4 + filter + checker (22 Dec)"
echo "==> Chat here: http://127.0.0.1:${A1_DASHBOARD_PORT}/"
echo "==> Port 8080 is the model server only. Do not chat there."
exec python "${ROOT}/scripts/live_dashboard.py"
