# Local results for tasks 3e, 5b, 6 and 7

Accuracy only, measured on a laptop GPU (RTX 5080, llama.cpp `d1eb0de`, CUDA). Speed, memory and power must come from the Pi.

- **Workload:** 12 test tasks, seeds 1, 2 and 3, long-context mode unless marked short. Values are mean ± sample SD over seeds.
- **Stack:** Q8_0 weights, prompt cache, 32k window, f16 KV cache, thinking on. Each row changes only what it names. "Filter" removes benchmark padding from tool outputs and caps each output at 4,000 characters.
- **Scoring:** a session that errors counts as a failure, and its unreached turns count as wrong.
- **Reproduce:** `python scripts/run_local_tasks.py 3e 7 6 5b`. Full numbers: `docs/data/local_tasks/summary.json`.

## 3e: single turn vs full session

| Per-turn accuracy | Short outputs | Long outputs |
|---|---|---|
| Single turn (earlier turns corrected) | 80.7% ± 3.1 | 74.0% ± 4.0 |
| Full session (free run) | 70.7% ± 7.6 | 44.0% ± 10.0 |

Carrying over its own earlier turns costs the model about 30 points with long outputs and 10 with short ones. Long outputs alone cost about 7 points. In each long free run, 2 of 12 sessions exceeded the 32k window; this is included in the 44.0%. Every tool call was valid in all four setups.

## 7: context management

| | Full outputs | Filter |
|---|---|---|
| Per-turn accuracy | 44.0% ± 10.0 | 64.0% ± 5.3 |
| Session success | 8.3% ± 0.0 | 38.9% ± 4.8 |
| Mean final prompt | 17,825 tokens | 6,606 tokens |
| Sessions over the window | 2 of 12 | 0 of 12 |
| Early-detail checks passed | 0 of 6 | 6 of 6 |

**Keep.** Limit: the filter knows the benchmark's padding and removes it, so the gain on real tool outputs may be smaller.

## 6: layer removal (Q8 + filter)

Blocks 25 and 26 (numbered from 0) were removed, chosen by cosine importance on train traces. Recovery is one LoRA pass over 115 train tool calls.

| | File | Per-turn | Session success | Early detail | Calls per session |
|---|---|---|---|---|---|
| Original | 2.17 GB | 64.0% ± 5.3 | 38.9% ± 4.8 | 6 of 6 | 5 |
| 2 blocks removed | 1.73 GB | 2.7% ± 1.1 | 0% | 0 of 6 | 2 |
| 2 blocks removed + LoRA | 1.73 GB | 64.7% ± 10.1 | 41.7% ± 8.3 | 1 of 6 | 31 |

**Discard** removal alone. The recovered model matches the original on the 12 tasks but repeats tool calls and loses early details. The original model was not LoRA-tuned, so the comparison does not separate removal from tuning.

## 5b: Q4_K_M with our own imatrix (filter)

The imatrix uses all 607 chunks of 512 tokens from train traces only.

| | File | Per-turn | Per seed | Session success | Early detail |
|---|---|---|---|---|---|
| Q8_0 | 2.17 GB | 64.0% ± 5.3 | 70, 60, 62 | 38.9% ± 4.8 | 6 of 6 |
| Q4_K_M, no imatrix | 1.28 GB | 55.3% ± 3.1 | 52, 56, 58 | 13.9% ± 4.8 | 6 of 6 |
| Q4_K_M + train imatrix | 1.28 GB | 70.0% ± 12.5 | 56, 74, 80 | 38.9% ± 12.7 | 6 of 6 |

The imatrix helps Q4 on average. Its spread across seeds is too large to claim it beats Q8. This is a different file from the imatrix Q4 already measured on the Pi, so it needs its own Pi run.

## Files

| GGUF | SHA-256 |
|---|---|
| `qwen3-1.7b-q8_0.gguf` (same as the Pi) | `674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a` |
| `qwen3-1.7b-drop2-recovered-q8_0.gguf` | `8b5c748ac795d1e363788237b0fb43bd4f81f6af95e65c301eed749e3698637a` |
| `qwen3-1.7b-q4_k_m_imatrix_train.gguf` | `22b4c688c5e3616d9a1af58c3e71c91ae3eddbc0b7860caf7fc7d28186df18a6` |

On the Pi, use `local_q8_filter`, `local_recovered` and `local_q4_imatrix` from `configs/final.yaml`.
