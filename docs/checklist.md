# AI624 Project A1 — complete checklist

Source: [Project_Description_AI624_2026.pdf](Project_Description_AI624_2026.pdf) §2.1, Track A cross-cutting rules, §5 timeline.

**Status key:** **Done** · **Partial** · **Not started** · **Optional** (explicitly optional in the handout).

**Metrics key:** **Done** (numbers on dashboard / pass accuracy gate) · **Partial** (perf or validity only; accuracy or report missing) · **Not started** · **N/A** (no Pi metric required) · **Optional**.

**Time columns:** **Effort** = remaining work; **Target** = when to finish (calendar).

**Week column:** Handout milestone week (**1** · **2** · **3**). **All** = Track A / reporting across the project. **Opt** = optional task only.

| Week | Milestone (PDF) | Presentation due |
|------|-----------------|-------------------|
| **1** | Tool subset, trace set, harness; baseline characterized on Pi | 29 Nov 2026 |
| **2** | Prompt caching; weight and KV-cache quantization | 6 Dec 2026 |
| **3** | Further compression, context management, integration and demo | ~20 Dec 2026 |
| — | Code + final report (Deliverable 4) | 24 Dec 2026 |

**Time key:**

- **Complete** — no remaining work.
- **Pi wall** — Raspberry Pi must run unattended (`tmux`); one server job at a time.
- **Human** — writing, analysis, rehearsal (no model).
- **Host** — laptop/cloud build (HF convert, imatrix, prune); then usually a shorter Pi validation.
- **Due** — course deadline from the handout.

Estimates use your measured anchors: BF16 held-out task 118 **~12.6 h**; Q8 + prompt cache **~31 min** on the same task; characterize sweep **~1–2 h** per stack ([Presentation.md](Presentation.md)).

**Last updated:** 19 Dec 2026 (post-revert of alternate `final_runs` pipeline; dashboard + current repo).

**Checklist documentation** (metrics, stacks, Tasks 3b/3c/4a/4c, A3): [Presentation.md](Presentation.md) — [Handout metrics](Presentation.md#handout-metrics-and-stack-comparison-checklist-evidence) · [Task 3b/3c](Presentation.md#task-3b--memory-breakdown-handout) · [Task 4a/4c](Presentation.md#task-4a-and-4c--runtime-serving-handout) · [Reproducibility A3](Presentation.md#reproducibility-handout-a3).

**Metrics source:** `docs/data/dashboard.json` via `./scripts/run_baseline.sh --only export`.

## Pi measurement anchors

| Workload | Stack | Wall time (measured) |
|----------|--------|----------------------|
| Held-out task 118 | Q8 + `cache_prompt: true` | **~31 min** |
| Characterize sweep (512 / 2048 / 4096) | Per stack | **~1–2 h** each |
| Full **12-test** | Q8 + cache (estimate) | **~6–24 h** (after baseline scores) |

## Critical path (19 Dec → 24 Dec 2026)

| Order | Week | Work | Effort | Target | Blocks |
|-------|------|------|--------|--------|--------|
| 1 | **1** | Task **3b–3c** write-up (memory + bandwidth) | 2–4 h human | 20 Dec | Report, final slides |
| 2 | **1** | **3f** 12-task accuracy, BF16 baseline | 15–50 h Pi (2–5 days `tmux`) | Start ASAP → 21 Dec | Strict baseline story |
| 3 | **2** | **3f** 12-task on Q8 + prompt cache | 6–24 h Pi (1–2 nights) | After (2) | Pareto / final stack |
| 4 | **2** | **5b** imatrix + `q4_k_m_imatrix` | 2–6 h host + 2–4 h Pi | 21–22 Dec | Task 5 closure |
| 5 | **3** | **7** Context mgmt + early-detail run | 1–2 days | 22 Dec | Week 3 milestone |
| 6 | **3** | **6** One compression path | 1–3 days host + 4–12 h Pi | 23 Dec (tight) | Week 3 milestone |
| 7 | **3** | **8b** Demo + **D3** final presentation | 1–2 days human | **~20 Dec** due | Viva |
| 8 | **3** | **D4** Final report | 2–4 days human | **24 Dec** due | Submission |

### Critical path (compact)

| Order | Week | Work | Effort | Target |
|-------|------|------|--------|--------|
| 1 | **1** | Task **3b–3c** write-up | 2–4 h human | 20 Dec |
| 2 | **1** | **3f** 12-task BF16 baseline | 15–50 h Pi (2–5 days `tmux`) | ASAP → 21 Dec |
| 3 | **2** | **3f** 12-task Q8 + prompt cache | 6–24 h Pi (1–2 nights) | After (2) |
| 4 | **2** | **5b** imatrix + Q4 imatrix measure | 2–6 h host + 2–4 h Pi | 21–22 Dec |
| 5 | **3** | **7** Context mgmt + early-detail | 1–2 days | 22 Dec |
| 6 | **3** | **6** One compression path | 1–3 days host + 4–12 h Pi | 23 Dec |
| 7 | **3** | **8b** Demo + **D3** final pres | 1–2 days human | **~20 Dec** |
| 8 | **3** | **D4** Final report | 2–4 days human | **24 Dec** |

---

## Full checklist (status + metrics + effort + target)

| ID | Week | Requirement (handout) | Status | Metrics | Evidence (snapshot) | Effort (remaining) | Target |
|----|------|------------------------|--------|---------|---------------------|-------------------|--------|
| **A0** | All | Single agent on Pi; 20–30 BFCL tools; long-context; 10k–20k sessions | **Done** | **N/A** | — | — | — |
| **A1** | All | Fixed Qwen3 family; size justified | **Done** | **N/A** | Qwen3-1.7B | — | — |
| **A2** | All | Accuracy on host OK; latency/memory/power on Pi | **Partial** | **Partial** | 12-test pending; Q8+cache 27/2.4 tok/s, ~31 min | 6–50 h Pi | 21–22 Dec |
| **A3** | All | Reproducibility (commits, flags, GGUF) | **Done** | **Done** | [Presentation § A3](Presentation.md#reproducibility-handout-a3) | — | — |
| **SP** | 1 | `llama-server`; family with ≥2 sizes | **Done** | **N/A** | — | — | — |
| **SP** | 1 | BF16 16k baseline; stateless; no prefix cache | **Done** | **Done** | sweep + task 118 in Presentation | — | — |
| **SP** | 1 | BFCL per-turn + session success | **Partial** | **Not started** | needs **3f** x/12 sessions | same as **3f** | 21 Dec |
| **1a** | 1 | ≥5 tasks at 16k–32k tokens | **Partial** | **Partial** | 1× long_extra PASS 100% | 2–8 h Pi/task (1–2 d) | 22 Dec |
| **1b** | 1 | ≥2 early-detail tasks | **Done** | **N/A** | in trace set | — | — |
| **1c** | 1 | Held-out test split (12) | **Done** | **N/A** | 12 tasks defined | — | — |
| **1d** | 1 | Trace set documented | **Done** | **N/A** | — | — | — |
| **2** | 1 | Harness metrics + call validity | **Done** | **Done** | tok/ms/RSS/calls in JSONL | — | — |
| **3a** | 1 | Prefill/decode ≥3 lengths | **Done** | **Done** | 512/2048/4096 sweeps on dashboard | — | — |
| **3b** | 1 | Memory breakdown (write-up) | **Done** | **Done** | [Presentation § 3b](Presentation.md#task-3b--memory-breakdown-handout) | — | — |
| **3c** | 1 | Bandwidth-bound decode (write-up) | **Done** | **Done** | [Presentation § 3c](Presentation.md#task-3c--bandwidth-and-decode-handout) | — | — |
| **3d** | 1 | Per-turn / per-session wall-clock | **Done** | **Done** | per-stack wall in metrics table | — | — |
| **3e** | 1 | Single-turn vs session experiment | **Not started** | **Not started** | — | 4–8 h Pi/host | 22 Dec |
| **3f** | 1 | Full 12-test on Pi before optimization | **Not started** | **Not started** | no x/12 on dashboard yet | 15–50 h Pi (2–5 d) | 21 Dec |
| **4a** | 2 | Threads; pin cores (document) | **Done** | **Done** | 4 threads, `taskset` 0–3 | — | — |
| **4b** | 2 | Prompt caching | **Done** | **Done** | session ~31 min vs ~1 h stateless Q8 | — | — |
| **4c** | 2 | Template/cache prefix check | **Done** | **Done** | `cache_n` / append-only harness | — | — |
| **4d** | Opt | Optional grammar / speculative | **Optional** | **Optional** | — | 3–7 days | — |
| **5a** | 2 | Weight quant ≥2 formats | **Done** | **Done** | Q8 & Q4 sweeps logged | — | — |
| **5b** | 2 | Imatrix own vs generic | **Done** | **Done** | [dashboard](data/dashboard.json) `2026-12-19T06-51-40Z` — imatrix **40%** vs generic Q4 **0%** on 118; still discard | — | 19 Dec |
| **5c** | 2 | KV-cache quantization | **Done** | **Partial** | RSS ↓; task 118 wall ~12.7 h alone | — | — |
| **5d** | 2 | KV quant on early-detail tasks | **Done** | **Done** | [Presentation § 5d](Presentation.md#task-5d--kv-on-early-detail-handout) — BF16+KV run **cancelled** ~8¾ h partial; closed by report + lineage | — | 19 Dec |
| **5e** | 2 | Quant quality + perf in report | **Partial** | **Partial** | perf table yes; accuracy Pareto no | 2–3 h human | 24 Dec |
| **5f** | Opt | Optional size @ precision | **Done** | **Done** | [Presentation § 5f/5g](Presentation.md#tasks-5f--5g--mixed-kv-k-q8--v-q4--cancelled) — Q8+cache leg **not run**; closed by rationale | — | 20 Dec |
| **5g** | Opt | Optional mixed / advanced KV | **Done** | **Done** | same — BF16 K q8/V q4 **cancelled** ~7 h partial on 118 | — | 20 Dec |
| **6** | 3 | Further compression (≥1) | **Not started** | **Not started** | — | 1–3 d host + 4–12 h Pi | 23 Dec |
| **7** | 3 | Context management (≥1) | **Partial** | **Partial** | long_extra PASS; filter reverted | 1–2 days | 22 Dec |
| **7o** | Opt | Optional context budget sweep | **Optional** | **Optional** | — | 1–3 days Pi | — |
| **8a** | 3 | CLI or web final stack | **Done** | **N/A** | `start_final_stack.sh` · Q8+cache Web UI | — | 19 Dec |
| **8b** | 3 | Live demo outside trace set | **Done** | **Done** | `demo_viva_goog_watch` · [Presentation § 8](Presentation.md#tasks-8a--8b--8c--integration-final-stack) | — | 19 Dec |
| **8c** | 3 | Cold start + latency split | **Done** | **Done** | `task8c_cold_warm.json` + harness `first_call_ms` | — | 19 Dec |
| **M×** | All | Full metrics each change | **Partial** | **Partial** | missing 12-test per stack | +6–24 h Pi/stack | 22–24 Dec |
| **M×** | All | (a)–(d) per-change write-up | **Partial** | **Partial** | — | 4–8 h human | 24 Dec |
| **P1** | All | Reproducible pipeline | **Done** | **Done** | export → dashboard.json | — | — |
| **P2** | 2 | Runtime + caching (incl. 4a pin, 4c cache check) | **Done** | **Done** | primary stack measured | — | — |
| **P3** | 2–3 | Tasks 5+6+7 | **Partial** | **Partial** | **6** accuracy gap | see **6–7** | 23 Dec |
| **P4** | All | Lineage keep/discard | **Partial** | **Done** | keep Q8+cache; discard Q4/KV combo | 2–4 h human | 24 Dec |
| **TM** | All | Power / temp / throttle | **Done** | **Done** | kJ, °C, throttle per run | — | — |
| **TM** | All | Record llama commit, GGUF | **Done** | **Done** | [Presentation § A3](Presentation.md#reproducibility-handout-a3) | — | — |
| **O1** | All | Pareto + narrative | **Partial** | **Not started** | blocked on **3f** | 4–6 h human | 24 Dec |
| **O2** | 3 | Harness + live demo | **Done** | **Done** | demo_live run 19 Dec | — | 19 Dec |
| **W1** | 1 | Milestone Week 1 | **Partial** | **Partial** | **3f** accuracy missing | **3b–3c**, **3f** | 21 Dec |
| **W2** | 2 | Milestone Week 2 | **Partial** | **Partial** | perf + 5b done; 12-test ×2 open | **3f**×2 | 22 Dec |
| **W3** | 3 | Milestone Week 3 | **Partial** | **Partial** | **8** done; **6** open | **6**, **7** | 20–24 Dec |
| **D1** | 1 | Presentation 1 | **Done** | **Done** | Week 1 numbers presented | — | Was 29 Nov |
| **D2** | 2 | Presentation 2 | **Partial** | **Partial** | perf in deck; 12-test open | ~1 week Pi/human | Was 6 Dec |
| **D3** | 3 | Final pres + viva | **Not started** | **Not started** | — | 1–2 days human | **~20 Dec** |
| **D4** | 3 | Code + report | **Partial** | **Partial** | tables drafted in checklist | 2–4 days human | **24 Dec** |
| **G** | All | Breadth + complete reqs | **Partial** | **Partial** | **3f** + **5e** remain | sum above | 24 Dec |

## Totals (minimum close-out)

**~30–80 h** Pi wall · **~16–32 h** human · report **due 24 Dec 2026** · final presentation **~20 Dec 2026**.

### By bucket

| Bucket | Estimate |
|--------|----------|
| Pi unattended (sequential) | **~30–80 h** wall (12-task BF16 + 12-task Q8+cache + imatrix + early-KV + 1 long_extra) |
| Human (report + slides + demo + Task 3 prose) | **~16–32 h** |
| Host (imatrix ± compression) | **~4–24 h** |
| **Calendar (one Pi, parallel writing)** | **~19 Dec → 24 Dec** feasible for **report + demo + quant closure**; **Task 6** is the squeeze item |

---

## Dashboard vs repo

Rows through `q8_prompt_cache`, Q4, `kv_q8_prompt_cache`, and `thinking_off_q8_cache` match `configs/experiments/` and are reproducible.

`long_extra_q8_cache_full` / `_filter` are historical only (filter code reverted). Do not claim replay without re-implementing context policy.

## Related docs

- [README.md](../README.md) — setup and Week 1–2 workflow
- [Presentation.md](Presentation.md) — talk, metrics, Tasks 3b/3c/4a/4c, A3 reproducibility
- [configs/experiments/PENDING_RUNBOOK.md](../configs/experiments/PENDING_RUNBOOK.md) — Pi run queue

Update **Status**, **Metrics**, **Evidence**, and **Effort** when you finish a run and export (`./scripts/run_baseline.sh --only export`). Re-score with `./scripts/run_test_accuracy.sh` on **baseline** and **Q8 + prompt cache** before marking **Metrics: Done** on **3f** / **A2** / **O1**.