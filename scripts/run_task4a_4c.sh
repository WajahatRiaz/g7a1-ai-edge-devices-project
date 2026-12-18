#!/usr/bin/env bash
# Task 4a (core pin) + 4c (template/cache check). Expect llama-server on :8080 (TASKSET_CPUS=0-3).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CFG="${A1_CONFIG:-${ROOT}/configs/experiments/q8_prompt_cache.yaml}"
STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
OUT="${ROOT}/results/baseline/task4_checks/${STAMP}"
mkdir -p "$OUT"

log() { echo "[task4] $*" | tee -a "${OUT}/run.log"; }

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY=python3
fi

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
log "Waiting for ${BASE_URL}/health ..."
for _ in $(seq 1 120); do
  if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    log "Server healthy."
    break
  fi
  sleep 2
done
curl -sf "${BASE_URL}/health" >/dev/null || {
  log "No server. Start in another tmux pane:"
  log "  TASKSET_CPUS=0-3 A1_CONFIG=${CFG} ./scripts/start_server.sh"
  exit 1
}

log "=== Task 4a: topology and CPU affinity ==="
{
  echo "TASKSET_CPUS=${TASKSET_CPUS:-not set on client}"
  echo "nproc=$(nproc)"
  lscpu
  if pid="$(pgrep -f 'llama-server' | head -1)"; then
    echo "llama-server pid=${pid}"
    taskset -p "${pid}" 2>/dev/null || true
    grep -E 'Cpus_allowed_list|Threads' "/proc/${pid}/status" 2>/dev/null || true
  fi
  "${PY}" "${ROOT}/scripts/read_server_config.py" "${CFG}" 2>/dev/null | grep -E 'A1_THREADS|A1_GGUF' || true
} | tee "${OUT}/4a_topology.txt"

log "=== Task 4a: short characterize (512,2048) with taskset 0-3 on client ==="
export A1_RESULTS_DIR="${OUT}"
if [[ -x "${ROOT}/scripts/sample_device.sh" ]]; then
  WRAP=(./scripts/sample_device.sh --)
else
  WRAP=()
fi
taskset -c 0-3 "${WRAP[@]}" taskset -c 0-3 \
  "${PY}" "${ROOT}/scripts/characterize_baseline.py" \
  --config "${CFG}" \
  --lengths 512,2048 \
  | tee "${OUT}/4a_characterize.log"
mv -f "${OUT}/characterization.json" "${OUT}/4a_characterization.json" 2>/dev/null || true

log "=== Task 4c: apply-template prefix + cache_n probes ==="
taskset -c 0-3 "${PY}" "${ROOT}/scripts/check_cache_template.py" \
  --config "${CFG}" \
  --out "${OUT}/4c_template_cache.json" \
  | tee "${OUT}/4c.log"

log "Done. Artifacts under ${OUT}"