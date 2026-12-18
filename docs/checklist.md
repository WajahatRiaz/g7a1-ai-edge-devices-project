# AI624 Project A1 — complete checklist

Source: [Project_Description_AI624_2026.pdf](Project_Description_AI624_2026.pdf) §2.1, Track A cross-cutting rules, §5 timeline.

**Status key:** **Done** · **Partial** · **Not started** · **Optional** (explicitly optional in the handout).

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

## Pi measurement anchors

| Workload | Stack | Wall time (measured) |
|----------|--------|----------------------|
| Held-out test task `multi_turn_long_context_118` | BF16, `cache_prompt: false` | **~12.6 h** |
| Same task | Q8 + `cache_prompt: true` | **~31 min** |
| Characterize sweep (512 / 2048 / 4096) | Per stack | **~1–2 h** each |

Use these to scale **3f** (12 tasks): BF16 often **~15–50 h** total; Q8+cache often **~6–24 h** (tasks vary).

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

## Full checklist (status + time + week)

| ID | Week | Requirement (handout) | Status | Effort (remaining) | Target |
|----|------|------------------------|--------|-------------------|--------|
| **A0** | All | Single agent on Pi; 20–30 BFCL tools; long-context; 10k–20k sessions | **Done** | — | — |
| **A1** | All | Fixed Qwen3 family; size justified | **Done** | — | — |
| **A2** | All | Accuracy on host OK; latency/memory/power on Pi | **Partial** | 6–50 h Pi | 21–22 Dec |
| **A3** | All | Reproducibility (commits, flags, GGUF) | **Partial** | 1–2 h human | 24 Dec |
| **SP** | 1 | `llama-server`; family with ≥2 sizes | **Done** | — | — |
| **SP** | 1 | BF16 16k baseline; stateless; no prefix cache | **Done** | — | — |
| **SP** | 1 | BFCL per-turn + session success | **Partial** | Same as **3f** | 21 Dec |
| **1a** | 1 | ≥5 tasks at 16k–32k tokens | **Partial** | 2–8 h Pi/task (1–2 days total) | 22 Dec |
| **1b** | 1 | ≥2 early-detail tasks | **Done** | — | — |
| **1c** | 1 | Held-out test split (12) | **Done** | — | — |
| **1d** | 1 | Trace set documented | **Done** | — | — |
| **2** | 1 | Harness metrics + call validity | **Done** | — | — |
| **3a** | 1 | Prefill/decode ≥3 lengths | **Done** | — | — |
| **3b** | 1 | Memory breakdown (write-up) | **Partial** | 1–2 h human | 20 Dec |
| **3c** | 1 | Bandwidth-bound decode (write-up) | **Partial** | 1–2 h human | 20 Dec |
| **3d** | 1 | Per-turn / per-session wall-clock | **Done** | — | — |
| **3e** | 1 | Single-turn vs session experiment | **Not started** | 4–8 h Pi/host | 22 Dec |
| **3f** | 1 | Full 12-test on Pi before optimization | **Not started** | 15–50 h Pi (2–5 days) | 21 Dec |
| **4a** | 2 | Threads; pin cores (document) | **Partial** | 1–2 h human | 20 Dec |
| **4b** | 2 | Prompt caching | **Done** | — | — |
| **4c** | 2 | Template/cache prefix check | **Partial** | 2–4 h | 22 Dec |
| **4d** | Opt | Optional grammar / speculative | **Optional** | 3–7 days | — |
| **5a** | 2 | Weight quant ≥2 formats | **Done** | — | — |
| **5b** | 2 | Imatrix own vs generic | **Not started** | 2–6 h host + 2–4 h Pi | 22 Dec |
| **5c** | 2 | KV-cache quantization | **Done** | — | — |
| **5d** | 2 | KV quant on early-detail tasks | **Not started** | 2–5 h Pi | 22 Dec |
| **5e** | 2 | Quant quality + perf in report | **Partial** | 2–3 h human | 24 Dec |
| **5f** | Opt | Optional size @ precision | **Optional** | 1–2 days Pi | — |
| **5g** | Opt | Optional mixed / advanced KV | **Optional** | 3–7 days | — |
| **6** | 3 | Further compression (≥1) | **Not started** | 1–3 days host + 4–12 h Pi | 23 Dec |
| **7** | 3 | Context management (≥1) | **Partial** | 1–2 days | 22 Dec |
| **7o** | Opt | Optional context budget sweep | **Optional** | 1–3 days Pi | — |
| **8a** | 3 | CLI or web final stack | **Partial** | 0–8 h human | 20 Dec |
| **8b** | 3 | Live demo outside trace set | **Not started** | 2–4 h human | **~20 Dec** |
| **8c** | 3 | Cold start + latency split | **Partial** | 1–2 h Pi | 20 Dec |
| **M×** | All | Full metrics each change | **Partial** | +6–24 h Pi/stack | 22–24 Dec |
| **M×** | All | (a)–(d) per-change write-up | **Partial** | 4–8 h human | 24 Dec |
| **P1** | All | Reproducible pipeline | **Done** | — | — |
| **P2** | 2 | Runtime + caching | **Done** | — | — |
| **P3** | 2–3 | Tasks 5+6+7 | **Partial** | See 5b–7 | 23 Dec |
| **P4** | All | Lineage keep/discard | **Partial** | 2–4 h human | 24 Dec |
| **TM** | All | Power / temp / throttle | **Done** | — | — |
| **TM** | All | Record llama commit, GGUF | **Partial** | 1 h human | 24 Dec |
| **O1** | All | Pareto + narrative | **Partial** | 4–6 h human | 24 Dec |
| **O2** | 3 | Harness + live demo | **Partial** | 2–4 h demo | 20 Dec |
| **W1** | 1 | Milestone Week 1 | **Partial** | 3b–3c, 3f | 21 Dec |
| **W2** | 2 | Milestone Week 2 | **Partial** | 5b, 5d, 3f×2 | 22 Dec |
| **W3** | 3 | Milestone Week 3 | **Not started** | 6, 7, 8 | 20–24 Dec |
| **D1** | 1 | Presentation 1 | **Done** | — | Was 29 Nov |
| **D2** | 2 | Presentation 2 | **Partial** | Extras ~1 week Pi/human | Was 6 Dec |
| **D3** | 3 | Final pres + viva | **Not started** | 1–2 days prep | **~20 Dec** |
| **D4** | 3 | Code + report | **Partial** | 2–4 days write | **24 Dec** |
| **G** | All | Breadth + complete reqs | **Partial** | Sum above | 24 Dec |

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
- [Presentation.md](Presentation.md) — measured durations
- [configs/experiments/PENDING_RUNBOOK.md](../configs/experiments/PENDING_RUNBOOK.md) — Pi run queue

Update **Status**, **Week** (if scope shifts), **Effort**, and **Target** when you finish a run and export (`./scripts/run_baseline.sh --only export`).