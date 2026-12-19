# Local results for tasks 3e, 5b, 6 and 7 (16k window)

Accuracy only, measured on a laptop GPU (RTX 5080, llama.cpp `d1eb0de`, CUDA). Speed, memory and power must come from the Pi.

- **Workload:** 12 test tasks, seeds 1, 2 and 3, long-context mode unless marked short. Values are mean ± sample SD over seeds.
- **Stack:** Q8_0 weights, prompt cache, **16,384-token window**, f16 KV cache, thinking on. Each row changes only what it names. "Filter" removes benchmark padding from tool outputs and caps each output at 4,000 characters.
- **Why 16k:** with a 32k window the Pi peaked near 7.3 GiB of its 8 GB.
- **Which runs were repeated:** the two full-output setups were rerun at 16k. All other setups ran on a 32k server but never used more than 11,296 tokens. Repeating one filter run (seed 1) at 16k gave the same scores and token counts.
- **Scoring:** a session that runs out of context counts as a failed session. The turns it finished are scored; the interrupted turn and later ones count as wrong.
- **Reproduce:** `python scripts/run_local_tasks.py 3e 7 6 5b`.

## 3e: single turn vs full session

| Correct turns | Short outputs | Long outputs |
|---|---|---|
| Single turn (earlier turns corrected) | 80.7% ± 3.1 | 40.0% ± 3.5 |
| Full session (free run) | 70.7% ± 7.6 | 33.3% ± 2.3 |
| Turns finished before the window filled (single / session) | 100% / 100% | 61.3% / 63.3% |

Two separate causes:

1. **The model's own earlier mistakes** cost 10 points with short outputs (80.7% to 70.7%). With long outputs, on the 79 turns that both setups finished, the gap is 68% to 61%.
2. **The window.** With long outputs, about 38% of turns are never finished, even when every earlier turn is correct. This is the larger effect.

In full sessions, 19 of 36 ran out of context. With corrected turns it was 25 of 36 that stopped early, two of them on a malformed tool call.

Supporting check with a 32k window on the GPU (not usable on the Pi): corrected turns 74.7% ± 3.1, full sessions 48.0% ± 10.0. With room to finish, the cost of the model's own mistakes in long sessions is much larger, about 27 points. An earlier version of this file gave 74.0% and 44.0%, because it counted every turn of an overflowed session as wrong.

## 7: context management

| | Full outputs | Filter |
|---|---|---|
| Correct turns | 33.3% ± 2.3 | 64.0% ± 5.3 |
| Session success | 0% | 38.9% ± 4.8 |
| Sessions out of context | 19 of 36 | 0 of 36 |
| Turns finished | 63.3% ± 8.3 | 100% |
| Mean final prompt | 11,923 tokens | 6,606 tokens |
| Early-detail checks passed | 0 of 6 | 6 of 6 |

**Keep.** Without it, most long sessions cannot finish in a 16k window. Limit: the filter knows the benchmark's padding and removes it, so the gain on real tool outputs may be smaller.

## 6: layer removal (Q8 + filter)

Blocks 25 and 26 (numbered from 0) were removed, chosen by cosine importance on train traces. Recovery is one LoRA pass over 115 train tool calls.

| | File | Correct turns | Session success | Early detail | Calls per session |
|---|---|---|---|---|---|
| Original | 2.17 GB | 64.0% ± 5.3 | 38.9% ± 4.8 | 6 of 6 | 5 |
| 2 blocks removed | 1.73 GB | 2.7% ± 1.1 | 0% | 0 of 6 | 2 |
| 2 blocks removed + LoRA | 1.73 GB | 64.7% ± 10.1 | 41.7% ± 8.3 | 1 of 6 | 31 |

**Discard** removal alone. The recovered model matches the original on the 12 tasks but repeats tool calls and loses early details. The original model was not LoRA-tuned, so the comparison does not separate removal from tuning.

## 5b: Q4_K_M with our own imatrix (filter)

The imatrix uses all 607 chunks of 512 tokens from train traces only.

| | File | Correct turns | Per seed | Session success | Early detail |
|---|---|---|---|---|---|
| Q8_0 | 2.17 GB | 64.0% ± 5.3 | 70, 60, 62 | 38.9% ± 4.8 | 6 of 6 |
| Q4_K_M, no imatrix | 1.28 GB | 55.3% ± 3.1 | 52, 56, 58 | 13.9% ± 4.8 | 6 of 6 |
| Q4_K_M + train imatrix | 1.28 GB | 70.0% ± 12.5 | 56, 74, 80 | 38.9% ± 12.7 | 6 of 6 |

The imatrix helps Q4 on average. Its spread across seeds is too large to claim it beats Q8. This is a different file from the imatrix Q4 already measured on the Pi, so it needs its own Pi run.

## Thinking limits (Q4_K_M + train imatrix, filter)

Can a limit on thinking save time without losing accuracy? These runs use the 26 train tasks, so they can't be compared with the test-task tables above. Only the limit changes.

| Thinking limit | Correct turns | Session success | Tokens written per session |
|---|---|---|---|
| None | 62.1% ± 3.8 | 34.6% ± 3.8 | 1,767 |
| 512 tokens | 58.6% ± 3.4 | 29.5% ± 4.4 | 1,598 (-10%) |
| 256 tokens | 60.7% ± 1.2 | 35.9% ± 2.2 | 1,661 (-6%) |
| 128 tokens | 59.3% ± 1.2 | 32.1% ± 2.2 | 1,449 (-18%) |

**Discard.** No limit improved correct turns, and the savings are small, partly because the model makes more requests when its thinking is cut short. Most of the accuracy gaps are within chance. No limit was run on the test tasks or on Q8.

Rerun with `python scripts/run_thinking_limits.py`. Data is in `docs/data/thinking_limits/`.

**Speculative decoding** (`--spec-type ngram-simple`, a short check on 2 to 3 train tasks): with default settings 17% of guessed tokens were accepted. With shorter guesses (lookup 4, draft 4) 41% were accepted, covering 13% of the written text. The possible gain looks small, and its speed on the Pi was not measured.

## Files

| GGUF | SHA-256 |
|---|---|
| `qwen3-1.7b-q8_0.gguf` (same as the Pi) | `674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a` |
| `qwen3-1.7b-drop2-recovered-q8_0.gguf` | `8b5c748ac795d1e363788237b0fb43bd4f81f6af95e65c301eed749e3698637a` |
| `qwen3-1.7b-q4_k_m_imatrix_train.gguf` | `22b4c688c5e3616d9a1af58c3e71c91ae3eddbc0b7860caf7fc7d28186df18a6` |

Data in `docs/data/local_tasks/`: `summary.json` (averages and per-seed values), `summary_32k.json` (the two full-output setups at 32k), `metadata.json` (hardware, versions, model checksums) and `runs/<setup>/seed-N/` (exact settings, and one JSON per session with tokens, times, calls, validity and scores). Times there are laptop GPU times, not Pi times.

On the Pi, use `local_q8_filter`, `local_recovered` and `local_q4_imatrix` from `configs/final.yaml`. All three use the 16k window.
