# 12-test accuracy on host + Pareto plots

**What:** BFCL session accuracy on the 12 test tasks for four stacks, run on a Google Colab T4 GPU
(handout: accuracy may run on a host with identical weights; latency, memory and power come from the Pi).
**Data:** [`data/host_accuracy/colab_t4_2026-12-18.json`](data/host_accuracy/colab_t4_2026-12-18.json) (per task).
**Plots:** `python scripts/pareto.py --host-accuracy docs/data/host_accuracy/colab_t4_2026-12-18.json`

## Setup (18 Dec 2026)

| Item | Value |
|---|---|
| Repo | `main` at `fb1044f` |
| llama.cpp | `d1eb0de` (same as the Pi), CUDA build, all layers on GPU |
| Server | `scripts/start_server.sh` with each config YAML |
| Harness | `scripts/run_harness.py --config <yaml> --split test` |
| BF16 GGUF | `7b147f8d…` — **matches the Pi** |
| Q8_0 GGUF | `674c649e…` — **matches the Pi** |
| Q4_K_M GGUF | `aad40483…` — **differs** from the Pi (`0763af70…`): re-quantized on x86 from the same BF16 |

## Results

| Stack (config) | Sessions (harness flag) | Sessions (every turn correct) | Per-turn accuracy |
|---|---|---|---|
| **Q8_0 + prompt cache** (`experiments/q8_prompt_cache.yaml`) | 5/12 | 4/12 | **35/50 = 70%** |
| BF16 baseline (`baseline.yaml`) | 3/12 | 3/12 | 29/50 = 58% |
| Q4_K_M (`experiments/q4_k_m.yaml`) ⚠️ | 3/12 | 3/12 | 29/50 = 58% |
| Q8_0 + cache, thinking off (`experiments/thinking_off_q8_cache.yaml`) | 3/12 | 3/12 | 23/50 = 46% |

**Reading it:** Q8 + prompt cache does not lose accuracy against the BF16 baseline (checklist gate
"no regression vs baseline"). Thinking off is ~3× faster on the Pi but loses accuracy.

## Pareto plots

Cost axes come from the held-out Pi run of task 118 (`docs/data/dashboard.json`); accuracy from the table above.
Stacks without a 12-test run are listed under each plot.

![accuracy vs session wall time](figures/pareto/pareto_wall_min.png)
![accuracy vs energy](figures/pareto/pareto_energy_kj.png)
![accuracy vs peak memory](figures/pareto/pareto_peak_gib.png)

Front: wall time and energy → thinking-off, **Q8 + cache**; peak memory → Q4_K_M, **Q8 + cache**.

## Caveats (keep in the report)

- One run per stack at the YAML sampling (e.g. temperature 0.6); a difference of one or two tasks can be noise.
- Q4_K_M weights are not byte-identical to the Pi file; treat its row as approximate.
- For `long_extra_*` tasks the harness `success` comes from the early-detail check, so it can be true with a failed turn; the "every turn correct" column is the strict count.
- Cost is one task on the Pi while accuracy is 12 tasks; older Pi energy uses 600 s power sampling (marked `*`).
