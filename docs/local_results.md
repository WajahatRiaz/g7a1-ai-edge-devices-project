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

## Checker, retry and fine-tuning (Q8 + filter)

Can the agent reach 85–90% correct turns? Three additions, all switched on in the `client` section of the config (`rules`, `checker`, `nudge`). All are off by default.

- **Rules:** a short list added to the system prompt. Examples: use the price the user names, look up the market price first, and send quoted text exactly.
- **Checker** (`src/a1_agent/checker.py`): stops a call before it runs if it uses a price, symbol, order ID or receiver that the user never gave and no tool ever returned. The model gets the reason and tries again. Each distinct call is stopped at most once, except a repeated order, which is always stopped. Stopped calls never run and are not scored. The checker never sees the reference answers.
- **Retry:** if the model replies without calling a tool, or with an empty reply, it is asked once more and must call a tool. It is also reminded once if a stopped call was never redone.

All three were tuned on the 26 train tasks only. The code was committed (`cb1d228`) before the single run on the test tasks.

**Practice tasks** (26 train tasks, seeds 1–3):

| Setup | Correct turns | Per seed | Session success | Stopped calls per session | Requests per session |
|---|---|---|---|---|---|
| Q8, rules only | 63.9% ± 5.2 | 58, 66, 67 | 34.6% | – | 8.7 |
| **Q8, rules + checker + retry** | **90.9% ± 2.6** | 88, 91, 94 | 66.7% | 0.51 | 10.3 |
| Q4_K_M + imatrix, rules + checker + retry | 85.3% ± 2.1 | 87, 85, 83 | 59.0% | 0.45 | 10.3 |
| Fine-tuned Q8, rules only | 71.2% ± 11.7 | 76, 58, 80 | 41.0% | – | 8.7 |
| Fine-tuned Q8, rules + checker + retry | 87.0% ± 2.2 | 86, 85, 90 | 61.5% | 0.27 | 9.9 |
| Fine-tuned Q4_K_M + imatrix, rules + checker + retry | 88.4% ± 3.2 | 92, 85, 88 | 62.8% | 0.35 | 9.8 |

**Test tasks, one run** (12 tasks, seeds 1–3):

| | Correct turns | Per seed | Session success | Early detail | Tokens written per session | Requests per session |
|---|---|---|---|---|---|---|
| Q8 + filter (before) | 64.0% ± 5.3 | 70, 60, 62 | 38.9% | 6 of 6 | 2,254 | 8.8 |
| **Q8 + filter + rules + checker + retry** | **90.0% ± 6.0** | 96, 90, 84 | 77.8% | 6 of 6 | 2,389 | 10.2 |

**Keep** the checker and retry. They add about 1.4 requests and 6% more written tokens per session. **Not yet measured on the Pi.** Earlier development rounds are in `docs/data/checker/r1` (75.8%) and `r2` (88.1%). `r2/code_snapshot` holds the code used for round 2.

**Fine-tuning** (LoRA r=16 on all linear layers, lr 2e-4, 195 steps of batch 8, about 20 min on the GPU):

- **Data:** 450 made-up tasks, 1,798 turns, generated by `scripts/make_finetune_tasks.py`. Prices, IDs and names are random. Tasks sharing any 6-word phrase with a train, test or demo task were dropped.
- **Training examples:** the original model tried each turn, starting from the correct history (`scripts/collect_finetune.py`, rules on, checker off). Only correct, clean answers were kept: 822 of 1,080 turns. The weakest kinds were messages to a person named by the user (26 of 97 kept) and buying after an account check (11 of 45 kept).
- **Training:** `scripts/finetune_lora.py`. Loss is on the assistant's answers only. Train loss went from 0.085 to 0.054. Validation loss went from 0.075 to 0.080, a sign of slight overfitting.

**Discard** fine-tuning for now. Without the checker it scores 7 points above the original with rules, but its seeds range from 58% to 80%. With the checker it scores 4 points below the original. It needs fewer stopped calls (0.27 vs 0.51 per session), so it learned something, but not enough. The fine-tuned model was not run on the test tasks, because it did not win on the practice tasks. It also changes the weights, which the shared-weights rule forbids.

**Fine-tuned Q4 + imatrix + checker** (round 4, `docs/data/checker/r4`, thinking on, same tasks and settings as round 3): 88.4% ± 3.2. That is 3.1 points above Q4 + imatrix + checker without fine-tuning (85.3%) and 1.4 points above fine-tuned Q8 + checker, but still 2.5 points below the original Q8 + checker. The gaps are about the size of the seed spread, so the order is not settled. It writes about 18% more tokens than the untuned Q4 (2,360 vs 2,000 per session), mostly thinking, so it would be slower on the Pi: an estimated 18–22 min per session, from Pi Q4 speeds (about 2.3 tokens/s writing, 32 tokens/s reading) with the prompt cache on. Not run on the test tasks or the Pi. Rerun with `python scripts/run_checker.py --split train --setups ft_q4_checker_nudge --out results/checker_r4`.

Rerun with `python scripts/run_checker.py --split train` (test: `--split test --setups q8_checker_nudge`). Data:
- `docs/data/checker/<round>/summary_<split>.json`, plus one JSON per session.
- `docs/data/finetune/`: kept turns in `turns/`, `turns/report.json` (yield per kind), `finetune.json` (loss curves and settings), and the logs.
- Synthetic tasks: `data/tasks/finetune.jsonl`.

## Files

| GGUF | SHA-256 |
|---|---|
| `qwen3-1.7b-q8_0.gguf` (same as the Pi) | `674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a` |
| `qwen3-1.7b-drop2-recovered-q8_0.gguf` | `8b5c748ac795d1e363788237b0fb43bd4f81f6af95e65c301eed749e3698637a` |
| `qwen3-1.7b-q4_k_m_imatrix_train.gguf` | `22b4c688c5e3616d9a1af58c3e71c91ae3eddbc0b7860caf7fc7d28186df18a6` |
| `qwen3-1.7b-tools-q8_0.gguf` (fine-tuned, not used) | `87d2cc2c0775963e7a5c4b2c26360930e69ec701eee1877590fae9b98f48e72c` |
| `qwen3-1.7b-tools-q4_k_m_imatrix.gguf` (fine-tuned, practice tasks only, round 4) | `5103e40e8663d0ad72dccd0aeb38a06261d5e42211fc6816fc6ee7330a1c2d57` |

Data in `docs/data/local_tasks/`: `summary.json` (averages and per-seed values), `summary_32k.json` (the two full-output setups at 32k), `metadata.json` (hardware, versions, model checksums) and `runs/<setup>/seed-N/` (exact settings, and one JSON per session with tokens, times, calls, validity and scores). Times there are laptop GPU times, not Pi times.

On the Pi, use `local_q8_filter`, `local_recovered` and `local_q4_imatrix` from `configs/final.yaml`. All three use the 16k window.
