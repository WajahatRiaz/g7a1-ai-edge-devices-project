#!/usr/bin/env bash
# Task 8a — serve the primary stack (Q8 weights + prompt cache) with llama-server Web UI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export A1_CONFIG="${A1_CONFIG:-configs/experiments/q8_prompt_cache.yaml}"
export TASKSET_CPUS="${TASKSET_CPUS:-0-3}"
export THREADS="${THREADS:-4}"
export THREADS_BATCH="${THREADS_BATCH:-4}"

echo "==> Task 8a — final stack"
echo "==> Config: ${A1_CONFIG}"
echo "==> Web UI: start this script, then open the URL printed by start_server.sh"
exec "${ROOT}/scripts/start_server.sh"