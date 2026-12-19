# A1 final experiments

Run from the repository root on Linux or WSL with the submodules initialized and `./setup.sh` complete. The final runner starts and stops its own server on the configured port. Leave that port free. Use identical model files, code, BFCL filler settings and task splits on the host and Pi. Set `A1_MODEL_REVISION` to the Hugging Face commit for copied GGUFs. The runner also records the GGUF digest, byte count, build flags and submodule commits.

## Full A1 comparison across tracks A–F

The `a1_` configurations keep BFCL long-context mode enabled from the BF16 baseline onward. They send all schemas in the system message and request textual tool calls without the server's tools API or a decoding grammar. The earlier experiments below use the native tools API and a mix of workload lengths. Keep those results separate.

1. **A, Pi baseline and runtime.** Check the existing Pi archives first. Record any missing baseline measurements and their actual dates. The course baseline uses BF16, a 16k window, the legacy 12,000-character limit per tool output and no prompt reuse. A context overflow is an incomplete measurement. Keep the log and disclose the limitation.
2. **B, evaluation.** Use identical model files and configurations on host and Pi. Compare isolated and free-running turns. Check the final token counts of all five extra tasks and verify both early details before claiming long-context coverage.
3. **C, quantization.** Build the weights described below. Compare `a1_plain`, `a1_own`, `a1_generic` and `a1_mixed_a` through `a1_mixed_c`. Each weight variant also has a `_32k` stage, `_full` for uncapped outputs, `_kv` for Q8 KV and `_filter` for filtered outputs. For example, `a1_mixed_b_filter` keeps the mixed B weights.
4. **D, compression.** Compare `a1_drop2` against `a1_q8_filter` and optional `a1_recovered` against `a1_drop2`. The pruned files are Q8. Report accuracy and call validity separately.
5. **E, integration.** Choose the configuration after checking accuracy, both recall checks and Pi costs. Use that run's resolved YAML for the live CLI. Rehearse a fresh task from a cold Pi and record a backup.
6. **F, reporting.** Fill in keep or discard decisions and reasons, retain failed candidates, and trace the chosen configuration through its parents. Use the resulting tables and plots for the slides, viva and nine-section report.

Example Q8 sequence for the course comparison, with all model files available. The Pi commands can take days. Run only missing measurements. Keep other weight candidates on the same test IDs and seeds.

```bash
# Raspberry Pi
python scripts/final_runs.py characterize a1_baseline
python scripts/final_runs.py pi a1_baseline --tasks all
# Use this same list on both machines
stacks=(a1_baseline a1_cache a1_q8 a1_q8_32k a1_q8_full a1_q8_kv a1_q8_filter a1_drop2)
# Host
python scripts/final_runs.py accuracy "${stacks[@]}"
python scripts/final_runs.py isolated a1_q8
python scripts/final_runs.py lengths a1_q8_full a1_q8_kv a1_q8_filter
# Raspberry Pi
python scripts/final_runs.py startup "${stacks[@]}"
python scripts/final_runs.py pi "${stacks[@]:1}" --tasks all
# Host after combining completed runs
python scripts/summarize_final.py --pi-task all --plots
```

The full-split summary lists missing Pi task IDs, leaves incomplete averages blank, takes the highest RSS and temperature, and averages the other per-session measurements equally. It reports any throttle flags observed. See `sweeps.csv` for the three-length baseline and `pareto-a1.png` for the A1 comparison. Keep task-118-only charts labelled as single-task performance.

## Host controls and model preparation

```bash
source .venv/bin/activate
python -m pip install pytest matplotlib
python -m pytest tests -q
python scripts/final_runs.py accuracy q8 q4 baseline cache
python scripts/final_runs.py isolated q8
python scripts/final_runs.py lengths long_q8
./scripts/phase_a2_quant_extras.sh
python scripts/final_runs.py accuracy plain own generic mixed_a mixed_b mixed_c
bash scripts/build_pruned.sh 2
python scripts/final_runs.py accuracy long_f16 long_q8 filter drop2
```

The first accuracy command uses existing Q8, Q4 and BF16 GGUFs. The default seeds are 1, 2 and 3. Pass `--seeds 1` to collect a first pass. The isolated comparison replays correct prior actions and tool responses before every prediction. Only free-running sessions count toward session success.

For the earlier stateless controls, use `python scripts/final_runs.py accuracy fp16 q8_stateless q4_stateless kv_only` with the same seeds. Measure those controls on the Pi if you plan to include them in the performance comparison.

The lengths run covers all five custom tasks plus task 118. Check final prompt sizes, the two recall verdicts, rendered prefix changes and actual cache reuse. A 32k allocation alone gives no evidence of a 16k prompt. Investigate short sessions and context overflow before making length claims.

The quantization script builds FP16-derived plain Q4, training-trace and generic Q4, plus three mixed variants. The generic control uses WikiText-2 training text via the pinned llama.cpp download helper (requires unzip), or pass a local text file as the first argument. Both imatrices use 512-token chunks and a limit of 128 chunks. Only training tasks with reference calls supply calibration traces. Mixed A protects output, embeddings and attention values with Q8 and down projections with Q6. B protects the first and last two blocks with Q8. C applies both with edge blocks taking precedence.

Layer drop ranks the 28 blocks by mean cosine distance across 24 windows of 512 tokens. The optional recovery experiment uses `.venv-convert/bin/python -m pip install peft` followed by `bash scripts/build_pruned.sh 2 --recover`. It fits rank-8 adapters on reference calls and merges them before GGUF conversion. Compare `recovered` against `drop2`. Score before deciding whether to keep either.

## Raspberry Pi

```bash
source .venv/bin/activate
bash scripts/pi_profile.sh
python scripts/final_runs.py startup baseline q8 q4
python scripts/final_runs.py pi q8 q4
python scripts/final_runs.py pi long_f16 long_q8 filter drop2 --tasks multi_turn_long_context_118 long_extra_01_early_price long_extra_02_early_order_id
python scripts/final_runs.py pi plain own generic mixed_a mixed_b mixed_c
python scripts/final_runs.py startup cache long_f16 long_q8 filter drop2 plain own generic mixed_a mixed_b mixed_c
```

The profile command saves the median of nine STREAM-style copy measurements on four cores, a Q8 thread sweep and a fresh four-thread BF16 control. The control reuses the historical prompt of approximately 512 tokens. Report the actual `control_prompt_tokens` from the server. The starter measures process launch through health and the first tool call, then retries the same request on the running server. Each Pi task gets an independent power trace. Specify `--tasks all` for the full test split. Check existing Pi archives before allocating time for a repeat of the historical BF16 run.

For a fresh baseline comparison on task 118, use `python scripts/final_runs.py pi baseline cache`. The historical BF16 record has an unsuccessful exit status and missing accuracy. Keep it separate from completed runs. Use the same held-out task and seed for every Pi configuration included in a chart.

## Compare and demonstrate

Combine the host and Pi run directories under `results/final/<stack>/<mode>/<timestamp>`. Each completed run has its own `completed.json`, server log and resolved YAML. Include `results/final/profile` for the bandwidth comparison. The legacy dashboard reads a separate history directory.

```bash
python scripts/summarize_final.py --plots
python scripts/agent_cli.py --config configs/experiments/q8_prompt_cache.yaml --cores 0-3
```

The summary writes `seeds.csv`, `sessions.csv`, `lineage.csv` and optional `pareto.png`. It uses the latest completed measurement for each repeated seed or Pi task. Error bars in the CSV are sample standard deviations. Missing data stays blank. The plots pair 12-task success with task 118 Pi cost by default. Use `--pi-task` to select another shared workload. Add measured verdicts with `--decisions decisions.csv` using columns `stack,decision,reason`. A candidate parent denotes the control to compare against. Promote a candidate after reviewing its complete metrics.

The plot for runs with BFCL filler enabled is saved separately as `pareto-long.png`. Use matching accuracy seeds and Pi seeds within each chart. The summary skips parent deltas across different filler settings.

For the demo, replace the example config with the selected run's `config.yaml`. Enter a fresh request before launch to exclude typing time from cold start. For example, ask for the account balance, buy three MSFT shares at the current quote and ask Alice's account to message Bob with the order ID. Type `/quit` to exit.

## Earlier Week 2 workflow

Completes strict handout items after the original Week 2 four-knob sweep. **Expect several days** on the Pi (12-task accuracy alone is long).

**Dashboard note:** Git commit `ffaad4e` added Q4/imatrix YAMLs and scripts here; **GitHub Pages only updates when** `results/baseline/history/<timestamp>/` contains a finished `meta.json` and you run `./scripts/export_dashboard.sh` (or `run_baseline.sh --only export --git-push`). Pushing configs alone does not create dashboard rows.

## One-time artifacts

```bash
./scripts/phase_a2_quant_extras.sh
```

The same script builds the legacy plain Q4 artifact if absent, plus the calibrated comparisons described above.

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
| `early_fact_kv_q8.yaml` | `long_extra_02_early_order_id` on test, Q8 weights, Q8 KV, prefix cache, 32k |
| `long_extra_q8_cache.yaml` | `long_extra_01_early_price` on test, Q8 weights, default KV, prefix cache, 32k |
| `thinking_off_q8_cache.yaml` | Non-thinking sampling on best weights |

## Still human-only (final milestone)

- Choose the final configuration, justify the kept and discarded changes, rehearse the live demo and submit the report by 24 Dec.
