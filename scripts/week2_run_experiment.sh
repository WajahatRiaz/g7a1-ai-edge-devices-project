#!/usr/bin/env bash
# Stop any llama-server, start one for a Week 2 YAML, wait for /health, run run_baseline (foreground).
# Usage: ./scripts/week2_run_experiment.sh configs/experiments/prompt_cache.yaml
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  echo "Usage: $0 configs/experiments/<name>.yaml" >&2
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

CONFIG_INPUT="$1"
if [[ "${CONFIG_INPUT}" = /* ]]; then
  CONFIG_ABS="${CONFIG_INPUT}"
  CONFIG_REL="${CONFIG_INPUT#"${ROOT}/"}"
else
  CONFIG_REL="${CONFIG_INPUT}"
  CONFIG_ABS="${ROOT}/${CONFIG_REL}"
fi

if [[ ! -f "${CONFIG_ABS}" ]]; then
  echo "Config not found: ${CONFIG_ABS}" >&2
  exit 1
fi

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi

HOST="$("${ROOT}/.venv/bin/python" - "${CONFIG_ABS}" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
srv = cfg.get("server") or {}
print(f"{srv.get('host', '127.0.0.1')} {srv.get('port', 8080)}")
PY
)"
read -r HEALTH_HOST HEALTH_PORT <<<"${HOST}"
BASE_URL="http://${HEALTH_HOST}:${HEALTH_PORT}"

LOG_DIR="${ROOT}/results/baseline"
mkdir -p "${LOG_DIR}"
SERVER_LOG="${LOG_DIR}/llama-server.log"

echo "==> Week 2 experiment: ${CONFIG_REL}"

pkill -f llama-server 2>/dev/null || true
sleep 1

echo "==> Starting llama-server (log: ${SERVER_LOG})"
A1_CONFIG="${CONFIG_REL}" ./scripts/start_server.sh >>"${SERVER_LOG}" 2>&1 &

echo "==> Waiting for ${BASE_URL}/health ..."
ready=false
for _ in $(seq 1 90); do
  if curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "${ready}" != true ]]; then
  echo "Server did not become healthy in time. See ${SERVER_LOG}" >&2
  exit 1
fi
echo "==> Server OK"

baseline_args=(--config "${CONFIG_REL}")
if [[ "${A1_NO_GIT_PUBLISH:-}" == 1 || "${A1_NO_GIT_PUSH:-}" == 1 ]]; then
  baseline_args+=(--no-git-push)
fi
echo "==> Running ./scripts/run_baseline.sh ${baseline_args[*]}"
./scripts/run_baseline.sh "${baseline_args[@]}"

echo "==> Done. llama-server is still running; stop with: pkill -f llama-server"