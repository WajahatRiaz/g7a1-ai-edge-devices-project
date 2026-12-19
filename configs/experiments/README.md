# Week 2 experiments (AI624 A1)

One knob per YAML. The BF16 baseline in `configs/baseline.yaml` is unchanged. Each experiment is a **sibling** config with `parent_baseline: baseline_bf16_stateless` and `dashboard.milestone_week: 2`.

| Config | Change | Server restart |
|--------|--------|----------------|
| `prompt_cache.yaml` | `client.cache_prompt: true` | `A1_CONFIG=configs/experiments/prompt_cache.yaml ./scripts/start_server.sh` (same BF16 GGUF) |
| `fp16_weights.yaml` | `models/qwen3-1.7b-f16.gguf` | Build with `./scripts/convert_fp16.sh`, then start with this `A1_CONFIG` |
| `weight_q8_0.yaml` | `models/qwen3-1.7b-q8_0.gguf` | `./scripts/quantize_weights.sh Q8_0`, then start with this `A1_CONFIG` |
| `kv_q8_0.yaml` | `server.cache_type_k/v: q8_0` | BF16 weights + `--cache-type-k q8_0 --cache-type-v q8_0` via `start_server.sh` |
| Task **5d** | early-detail ×2 + KV q8₀ | `./scripts/run_task5d_early_detail_kv.sh` (both `long_extra_01_early_price`, `long_extra_02_early_order_id`) |
| `q8_prompt_cache.yaml` | Q8 GGUF + `cache_prompt: true` | **Measured** Dec 2026 — primary candidate |
| `q4_k_m.yaml` | `models/qwen3-1.7b-q4_k_m.gguf` | Measured 8 Dec 2026 (`2026-12-08T09-36-12Z` held-out / `10-19-04Z` sweep) |
| Task **5b** | Q4_K_M + imatrix vs generic Q4 | `./scripts/run_task5b_imatrix.sh` (skips quant when GGUFs exist under `models/`) |
| Task **5f / 5g** | Mixed KV **K q8₀ · V q4₀** | `./scripts/run_task5fg_mixed_kv.sh` (`kv_k_q8_v_q4.yaml` then `q8_cache_kv_k_q8_v_q4.yaml`) |
| `q4_k_m_imatrix.yaml` | `models/qwen3-1.7b-q4_k_m_imatrix.gguf` | Measured via Task **5b** script |

Measure after each restart:

```bash
./scripts/run_baseline.sh --config configs/experiments/<name>.yaml
```

Or run the full Week 2 sequence (pauses for server restart unless `WEEK2_SKIP_CONFIRM=1`):

```bash
./scripts/run_week2.sh
```

**Phase scripts** (B* scripts restart server in the background, then run `run_baseline` in this terminal):

```bash
./scripts/week2_phase_a.sh
./scripts/week2_b1_prompt_cache.sh
./scripts/week2_b2_fp16_weights.sh
./scripts/week2_b3_weight_q8_0.sh
./scripts/week2_b4_kv_q8_0.sh
```

Server log: `results/baseline/llama-server.log`. Long runs block until `run_baseline` finishes (use your own tmux/screen around the script if needed).

Dashboard compares runs by model, weights, context, threads, `cache_prompt`, and KV cache type when set.

## Strict handout items still to run on the Pi

See **[PENDING_RUNBOOK.md](PENDING_RUNBOOK.md)** and `./scripts/run_manual_pending.sh`.