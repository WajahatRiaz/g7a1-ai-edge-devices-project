#!/usr/bin/env bash
# Run remaining manual / Week-2-strict items on the Pi (long — days of wall time).
#
#   ./scripts/phase_a2_quant_extras.sh          # artifacts only
#   ./scripts/run_manual_pending.sh             # full queue (interactive confirm each)
#   RUN=accuracy,q8_cache ./scripts/run_manual_pending.sh
#
# Phases (RUN comma list, default all):
#   artifacts   phase_a2_quant_extras.sh
#   accuracy_bf baseline full test split
#   accuracy_best  q8_prompt_cache full test split
#   q8_cache      combined stack session+sweep
#   kv_cache_combo kv_q8 + prompt cache
#   q4            Q4_K_M session+sweep
#   q4_imatrix    Q4_K_M imatrix session+sweep
#   early_kv      KV q8 early-fact test task
#   long_extra    long_extra_03 with Q8+cache
#   thinking_off  thinking off on Q8+cache
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN="${RUN:-artifacts,accuracy_bf,accuracy_best,q8_cache,kv_cache_combo,q4,q4_imatrix,early_kv,long_extra,thinking_off}"
IFS=',' read -r -a PHASES <<<"${RUN}"

want() {
  local key="$1"
  local p
  for p in "${PHASES[@]}"; do
    [[ "${p}" == "${key}" ]] && return 0
  done
  return 1
}

run_experiment() {
  local rel="$1"
  echo ""
  echo "########################################"
  echo "# ${rel}"
  echo "########################################"
  if [[ -z "${PENDING_SKIP_CONFIRM:-}" ]]; then
    read -r -p "Press Enter to start (server will be restarted)..."
  fi
  "${ROOT}/scripts/week2_run_experiment.sh" "${rel}"
}

run_accuracy() {
  local rel="$1"
  local label="$2"
  echo ""
  echo "########################################"
  echo "# accuracy: ${label} (${rel})"
  echo "########################################"
  pkill -f llama-server 2>/dev/null || true
  sleep 1
  A1_CONFIG="${rel}" ./scripts/start_server.sh >>"${ROOT}/results/baseline/llama-server.log" 2>&1 &
  local host port
  read -r host port < <("${ROOT}/.venv/bin/python" - "${ROOT}/${rel}" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
s = cfg.get("server") or {}
print(s.get("host", "127.0.0.1"), s.get("port", 8080))
PY
)
  local base="http://${host}:${port}"
  for _ in $(seq 1 90); do
    curl -fsS --max-time 5 "${base}/health" >/dev/null 2>&1 && break
    sleep 2
  done
  CONFIG="${rel}" ./scripts/run_test_accuracy.sh
  ./scripts/run_baseline.sh --only export --config "${rel}" || true
}

if want artifacts; then
  "${ROOT}/scripts/phase_a2_quant_extras.sh"
fi

if want accuracy_bf; then
  run_accuracy "configs/baseline.yaml" "baseline BF16"
fi

if want accuracy_best; then
  run_accuracy "configs/experiments/q8_prompt_cache.yaml" "Q8 + prompt cache"
fi

if want q8_cache; then
  run_experiment "configs/experiments/q8_prompt_cache.yaml"
fi

if want kv_cache_combo; then
  run_experiment "configs/experiments/kv_q8_prompt_cache.yaml"
fi

if want q4; then
  run_experiment "configs/experiments/q4_k_m.yaml"
fi

if want q4_imatrix; then
  run_experiment "configs/experiments/q4_k_m_imatrix.yaml"
fi

if want early_kv; then
  run_experiment "configs/experiments/early_fact_kv_q8.yaml"
fi

if want long_extra; then
  run_experiment "configs/experiments/long_extra_q8_cache.yaml"
fi

if want thinking_off; then
  run_experiment "configs/experiments/thinking_off_q8_cache.yaml"
fi

echo ""
echo "Pending batch finished. Update Presentation.md with new archives and ./scripts/run_baseline.sh --only export"