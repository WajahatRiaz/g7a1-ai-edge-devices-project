# Manual pending items — runbook

Completes strict handout items after the original Week 2 four-knob sweep. **Expect several days** on the Pi (12-task accuracy alone is long).

**Dashboard note:** Git commit `ffaad4e` added Q4/imatrix YAMLs and scripts here; **GitHub Pages only updates when** `results/baseline/history/<timestamp>/` contains a finished `meta.json` and you run `./scripts/export_dashboard.sh` (or `run_baseline.sh --only export --git-push`). Pushing configs alone does not create dashboard rows.

## One-time artifacts

```bash
./scripts/phase_a2_quant_extras.sh
```

Produces `qwen3-1.7b-q4_k_m.gguf`, `qwen3-1.7b.imatrix.gguf`, `qwen3-1.7b-q4_k_m_imatrix.gguf`.

## Full queue

```bash
./scripts/run_manual_pending.sh
```

Subset:

```bash
RUN=accuracy_bf,accuracy_best ./scripts/run_manual_pending.sh
PENDING_SKIP_CONFIRM=1 RUN=q8_cache ./scripts/run_manual_pending.sh
```

## Single steps

| Goal | Command |
|------|---------|
| 12-task baseline accuracy | `CONFIG=configs/baseline.yaml ./scripts/run_test_accuracy.sh` |
| 12-task best stack | `CONFIG=configs/experiments/q8_prompt_cache.yaml ./scripts/run_test_accuracy.sh` |
| Q8 + prompt cache measure | `./scripts/week2_run_experiment.sh configs/experiments/q8_prompt_cache.yaml` |
| KV q8 + prompt cache | `./scripts/week2_run_experiment.sh configs/experiments/kv_q8_prompt_cache.yaml` |
| Q4_K_M | `./scripts/week2_run_experiment.sh configs/experiments/q4_k_m.yaml` |
| Q4 + imatrix | `./scripts/week2_run_experiment.sh configs/experiments/q4_k_m_imatrix.yaml` |
| Early-fact + KV q8 | `./scripts/week2_run_experiment.sh configs/experiments/early_fact_kv_q8.yaml` |
| Long extra (16k–32k band) | `./scripts/week2_run_experiment.sh configs/experiments/long_extra_q8_cache.yaml` |
| Thinking off (Q8 + cache) | `./scripts/week2_run_experiment.sh configs/experiments/thinking_off_q8_cache.yaml` |

After each measurement: dashboard updates if `pi_scenarios.export.git_push` is true, or:

```bash
./scripts/run_baseline.sh --only export --git-push
```

## Config index

| File | Purpose |
|------|---------|
| `q8_prompt_cache.yaml` | **Recommended stack** — Q8 weights + `cache_prompt: true` |
| `kv_q8_prompt_cache.yaml` | KV q8_0 with prompt cache (retest discarded KV knob) |
| `q4_k_m.yaml` | Second weight quant tier |
| `q4_k_m_imatrix.yaml` | Q4 with project-task imatrix |
| `early_fact_kv_q8.yaml` | `long_extra_02_early_order` on test split, KV q8, stateless client |
| `long_extra_q8_cache.yaml` | `long_extra_03_fund_after_dump` with Q8 + cache |
| `thinking_off_q8_cache.yaml` | Non-thinking sampling on best weights |

## Still human-only (final milestone)

- Written report (24 Dec), live demo, context-management policy, LoRA/pruning — not automated here.