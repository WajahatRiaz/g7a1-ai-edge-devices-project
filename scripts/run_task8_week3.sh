#!/usr/bin/env bash
# Tasks 8a–8c: final stack server, cold/warm latency, live demo harness.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${A1_CONFIG:-configs/experiments/q8_prompt_cache.yaml}"
LOG="${ROOT}/results/baseline/task8_week3.log"
SERVER_LOG="${ROOT}/results/baseline/llama-server.log"
BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"

mkdir -p "${ROOT}/results/baseline"
: >"${LOG}"

exec > >(tee -a "${LOG}") 2>&1

echo "==> Task 8 (8a–8c) started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "==> Config: ${CONFIG}"

pkill -f llama-server 2>/dev/null || true
sleep 2

echo "==> 8a: starting final stack (Q8 + prompt cache, Web UI)"
export A1_CONFIG="${CONFIG}"
export TASKSET_CPUS="${TASKSET_CPUS:-0-3}"
export THREADS="${THREADS:-4}"
t0=$(date +%s.%N)
./scripts/start_server.sh >>"${SERVER_LOG}" 2>&1 &
server_pid=$!

echo "==> Waiting for ${BASE_URL}/health (cold boot)"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 2
done
t_health=$(date +%s.%N)
if [[ "${ready}" != true ]]; then
  echo "Server failed health check; see ${SERVER_LOG}" >&2
  exit 1
fi
cold_boot_s=$(python3 -c "print(round(${t_health} - ${t0}, 3))")
echo "==> Server healthy; cold_boot_to_health_s=${cold_boot_s}"
echo "==> 8a Web UI: ${BASE_URL}/"

echo "==> 8c: cold vs warm completion (/completion @ ~2048 tokens)"
./scripts/measure_cold_warm.py --config "${CONFIG}" --base-url "${BASE_URL}"
python3 -c "
import json
from pathlib import Path
p = Path('${ROOT}/results/baseline/task8c_cold_warm.json')
r = json.loads(p.read_text())
r['cold_boot_to_health_s'] = ${cold_boot_s}
p.write_text(json.dumps(r, indent=2) + '\n')
"

echo "==> 8b: live demo harness"
./scripts/run_live_demo.sh

echo "==> Task 8 finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "==> 8a: server still on ${BASE_URL}/ (pid ${server_pid}) — attach browser for viva"
echo "==> Stop server: pkill -f llama-server"