# Long Context Tool-Calling Agent

AI624 · AI on Edge Devices · Fall 2026  
**Track A — Project A1** · Group 7 · 8 GB Raspberry Pi 5

**Authors:** Abdullah Qureshi, Fatima Ghazanfer, M. Ali Siddique, Vijay Kumar, and Wajahat Riaz

On-device multi-turn tool calling with Qwen3 through [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`. Sessions grow to tens of thousands of tokens as tool outputs are appended; the agent must still emit a valid call at the end.

**Dashboard:** [wajahatriaz.github.io/g7a1-ai-edge-devices-project](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/)  
**Slides:** [docs/slides/final_presentation.pptx](docs/slides/final_presentation.pptx)  
**Report:** [docs/final_report/report.pdf](docs/final_report/report.pdf) · [docs/final_report/README.md](docs/final_report/README.md)  
**Demo:** [ui/README.md](ui/README.md) · [screencast](demo/Screencast%20from%202026-12-24%2019-51-38.webm)  
**Models:** [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine)

## Table of contents

1. [Overview](#1-overview)
2. [System diagram](#2-system-diagram)
3. [Milestones and progress](#3-milestones-and-progress)
4. [Tool subset and tasks](#4-tool-subset-and-tasks)
5. [Requirements](#5-requirements)
6. [Setup](#6-setup)
7. [Week 1 workflow](#7-week-1-workflow)
8. [Measurement notes](#8-measurement-notes)
9. [Repository layout](#9-repository-layout)

---

## 1. Overview

| | |
|---|---|
| **Runtime** | `llama.cpp` / `llama-server` (every token on device) |
| **Model family** | Qwen3, full attention in every layer (Qwen3.5 hybrids are out of scope) |
| **Baseline** | Qwen3-1.7B BF16, `cache_prompt: false`, thinking on, **16k** cache (`-c 16384` per [docs/Project_Description_AI624_2026.pdf](docs/Project_Description_AI624_2026.pdf)). **32k** does not fit 8 GB with BF16 weights. |
| **Tools** | ~20–30 BFCL multi-turn functions, long-context mode, must include TradingBot |
| **Out of scope** | Multi-agent orchestration; model served from another machine |

Inference, latency, memory, power, and held-out accuracy are measured on this Raspberry Pi 5. The written report is in [docs/final_report/report.pdf](docs/final_report/report.pdf), and the slides are in [docs/slides/final_presentation.pptx](docs/slides/final_presentation.pptx).

### Baseline rules (before any optimization)

- Qwen3-1.7B (or the 2–4B member of the family) in BF16
- 16k context (fits in 8 GB). On the Pi, time a session that processes about 10k tokens. A stateless resend much larger than that, such as ~36k tokens at ~1.4 tok/s, is about 7 hours and is prohibitively long for the baseline. Later experiments (FP16, prompt caching, quantization) are what should make those sessions feasible.
- Stateless client: full history resent every turn, prefix caching **off**
- All tool schemas in the system prompt
- Thinking on, which is the Qwen chat-template default. Sampling is Qwen's thinking-mode setting: temperature 0.6, top-p 0.95, top-k 20. Non-thinking mode skipped `fund_account` after login.
- Flash attention left at llama-server's default, `--flash-attn auto`

`llama-server` caches prompt prefixes by default. The baseline client must send `cache_prompt: false`. BF16 stays the baseline. If decode stays near 1.4 tok/s, an FP16 conversion is the first improvement to report, because the Pi has faster FP16 instructions. Do not replace the baseline weights with that conversion. Prompt caching is the next serving change. Score the full test split on the Pi with `./scripts/run_test_accuracy.sh` when you are ready for a long run.

---

## 2. System diagram

Each user turn: the model emits a tool call → the tool runs locally via BFCL backends → the result is appended to the chat context → the model continues.

```mermaid
flowchart LR
  U[User turn] --> H[Harness]
  H --> S[llama-server<br/>Qwen3 BF16 on the Pi]
  S --> C{Tool call?}
  C -->|yes| T[BFCL backend<br/>TradingBot / MessageAPI]
  T --> H
  C -->|no| D[End of turn]
  P[vcgencmd sampler] --> R[Dated history]
  H --> R
  R --> G[GitHub Pages dashboard]
```

The sampler runs beside the harness for the whole command. The client resends the full history on every turn and sets `cache_prompt: false`.

Improvement lineage (kept / discarded steps, same held-out split):

```mermaid
flowchart TD
  B[Baseline BF16<br/>cache_prompt=false] --> R[Runtime: threads, prompt cache]
  R --> Q[Weight + KV quantization]
  Q --> F[Further compression]
  F --> X[Context management]
  X --> I[Integration / demo]
```

---

## 3. Milestones and progress

Each change is applied on top of the last accepted configuration. Every step is measured on the same held-out split and marked **kept** or **discarded**. Discarded steps stay in the lineage.

| When | Due | Status | Deliverable |
|---|---|---|---|
| Week 1 presentation | 29 Nov 2026 | **Mostly complete** on the Pi | Tool subset, trace set, harness; one held-out session + characterization sweep on dashboard |
| Week 2 presentation | 6 Dec 2026 | Single-task measurements | Prompt caching, FP16, Q8, Q4 and KV quantization. Only the Q4 archive contains an accuracy score (0/5 turns). |
| Final presentation, demo, viva | 18 Dec per team plan, 20 Dec in handout | Experiment and CLI code added, measurements pending | Further compression, context management, live demo |
| Code and report | 24 Dec 2026 | Pending | Documented code and written report |

**Final experiments.** See the [runbook](configs/experiments/PENDING_RUNBOOK.md) and [candidate configurations](configs/final.yaml). The historical BF16 task 118 archive has exit code 1 and missing session accuracy. Its actual decode thread count was unrecorded and may have been two. Treat its timing as historical evidence with these limitations. The current YAML specifies four decode threads. The original harness cut each tool response after 12,000 characters. The new controls expose this as `legacy` alongside `full` and `filter`.

### 3.1 Week 1 checklist

Legend: `[x]` done · `[ ]` still open. Accuracy can run on a host with identical weights and settings. Report device performance from the Pi.

#### Infrastructure

- [x] Repo layout, `setup.sh`, lean `.venv`, `.venv-convert`
- [x] Submodules: `third_party/llama.cpp` (`d1eb0de`), `third_party/gorilla`
- [x] Native `llama-server`, `llama-cli`, `llama-quantize`, and `llama-imatrix` built on this Pi 5
- [x] Download `Qwen/Qwen3-1.7B` and convert `models/qwen3-1.7b-bf16.gguf`
- [x] Serve BF16 on the Pi (`127.0.0.1:8080`, `-c 16384`, `-np 1`, `-t 2`, `-tb 4`)
- [x] Dated power and thermal traces, GitHub Pages dashboard
- [x] TradingBot long-context filler cap in the shared `long_context.py` (`setup.sh` reapplies it)

#### Task 1 — tool subset and long session

- [x] Fixed subset: TradingBot (20) + MessageAPI (10) = 30 tools
- [x] BFCL long-context tasks for that subset (33 tasks)
- [x] Train (26) / test (12) hold-out
- [x] Five project long tasks; two early-detail tasks sit in the test split
- [ ] A finished session whose tool output is in the manual's 16k–32k range, after the filler cap (median tool context should fall near 8–11k tokens)

#### Task 2 — client harness

- [x] `src/a1_agent` harness (client, BFCL backends, parse/validate)
- [x] Per-turn token and timing logs, call validity
- [x] `cache_prompt: false`, schemas in the system prompt
- [x] Thinking on, with Qwen thinking-mode sampling (temperature 0.6, top-p 0.95, top-k 20)
- [x] Pi harness log for default held-out task (`multi_turn_long_context_118`, 5/5 calls) — `results/baseline/history/2026-11-27T09-37-23Z/`

#### Task 3 — baseline characterization

- [x] Prefill/decode sweep at 512, 2048, and 4096 with power and temperature — `results/baseline/history/2026-11-29T05-25-53Z/`
- [ ] Peak memory breakdown and bandwidth-bound decode write-up (numbers exist on dashboard; needs a short analysis for the PDF §2.1 Task 3 bullet)
- [ ] Full held-out test split on the Pi (`./scripts/run_test_accuracy.sh`)
- [ ] Sessions in the 16k–32k range with functional success checks (long_extra tasks), or defer until FP16 / prompt caching

### 3.2 Next steps (course PDF §2.1 and Week 2, 6 Dec 2026)

Aligned with [docs/Project_Description_AI624_2026.pdf](docs/Project_Description_AI624_2026.pdf): Week 1 is **substantially met** for the first presentation; the items below close gaps before optimization work and Week 2.

**Before Week 2 experiments (prompt caching, quantization)**

1. **Document Task 3 analysis** — Compare the held-out peak RSS (5.69 GiB), sweep peak RSS (6.13 GiB), component buffer sizes and estimated decode traffic with measured copy bandwidth.
2. **Score the full test split on the Pi** — PDF baseline expectation before optimization:

   ```bash
   tmux new-session -d -s accuracy \
     'cd ~/g7a1-ai-edge-devices-project && ./scripts/run_test_accuracy.sh 2>&1 | tee -a results/baseline/run_test_accuracy.log'
   ```

   Use `--limit N` or `--task-id` for partial runs while debugging. Export when done: `./scripts/run_baseline.sh --only export --git-push`.

3. **Keep `llama-server` stable** — One BF16 server at `-c 16384`; do not change weights until the baseline numbers are frozen in the report.

**Week 2 (due 6 Dec 2026)**

4. **Prompt caching** — `configs/experiments/prompt_cache.yaml` (`cache_prompt: true`). Restart server, then `./scripts/run_baseline.sh --config configs/experiments/prompt_cache.yaml`.
5. **Weight / KV quantization** — FP16 and Q8 GGUFs stay separate from the baseline file:
   - `./scripts/convert_fp16.sh` → `configs/experiments/fp16_weights.yaml`
   - `./scripts/quantize_weights.sh Q8_0` → `configs/experiments/weight_q8_0.yaml`
   - `configs/experiments/kv_q8_0.yaml` — BF16 weights, KV `q8_0` via `start_server.sh`
6. **Batch helper** — `./scripts/run_week2.sh` walks experiments in order (you restart `llama-server` with `A1_CONFIG=...` between stacks). See [configs/experiments/README.md](configs/experiments/README.md).

**Later (final milestone)**

7. Long **16k–32k** `long_extra` sessions with success checks, further compression, context management, live demo, written report (24 Dec 2026).

**Housekeeping**

- Full baseline on the Pi: `./scripts/run_baseline.sh` (session → characterize → export); partial steps use `--only` and respect `pi_scenarios.export.git_push` in `configs/baseline.yaml`.
- After a Pi run, export with `./scripts/run_baseline.sh --only export` so the dashboard matches the latest archives.

---

## 4. Tool subset and tasks

Configured in [`configs/tool_subset.json`](configs/tool_subset.json).

| Backend | Tools | Role |
|---|---|---|
| TradingBot | 20 | Required. Long-context mode appends filler after the real records. |
| MessageAPI | 10 | Second BFCL backend; brings the set to 30 tools. |

Qwen3 tokenizes digits separately, so the uncapped TradingBot filler is much longer than the ~11k tokens named in the project description. A course note measured about 31.6k tokens for one `get_stock_info` and about 49.3k for `get_transaction_history`, with TradingBot sessions at a median of 32–36k tokens. `setup.sh` caps the filler lists at the end of `long_context.py` (`MA` and watchlist 500, transaction history 100). That file is the one both the agent and the checker import. After the cap, the same note expects `get_stock_info` near 7.9k tokens and `get_transaction_history` near 4.9k, and a session median of 8–11k tokens of tool output. A local check of `get_stock_info("AAPL")` returned 7,983 characters of compact JSON. The filler is not written into account state, so scoring of the real records is unchanged.

**BFCL source:** `BFCL_v4_multi_turn_long_context.json`, keeping tasks where  
`involved_classes ⊆ {TradingBot, MessageAPI}` and TradingBot is present.

**Extras:** five project tasks in `data/tasks/long_extra.jsonl`, written by `scripts/prepare_tasks.py`. Two of them, in the test split, need a detail planted early in the session:

| Task | Turn 1 (plant the detail) | Turns 2–3 (bury it) | Turn 4 (use it) |
|---|---|---|---|
| `long_extra_01_early_price` | Look up the NVDA price; 220.34 comes back in the tool result | transaction history, Technology stocks; watchlist, order history | Buy 10 NVDA "at the price you told me at the start", without looking it up again |
| `long_extra_02_early_order_id` | Buy 5 AAPL; order id 12446 comes back in the tool result | transaction history, Technology stocks; watchlist, account info, GOOG stock info | Cancel "the order you placed at the start", without checking order history. 12345 (the old order, and the account id) is the tempting wrong answer |

The user never types the value. On the ground-truth path it appears only in turn 1's tool output (checked by `tests/test_early_detail.py` in both long-context modes). The `early_detail_used` check passes only if:

1. turn 1 made the planting call (the lookup, or the order);
2. the last turn made the right call with the remembered value (`order_type` included);
3. no lookup tool was called after turn 1 (`get_stock_info` for the price task, since in long-context mode every symbol's filler holds 220.34; `get_order_history` / `get_order_details` for the order task);
4. exactly one order was created or changed during the last turn, and it is the expected one (a new Buy at that price, or order 12446 now Cancelled).

Its reasons are saved as `success_check_detail` in the session log. Both tasks also carry ground truth, so they get BFCL per-turn accuracy too. The two can disagree: BFCL allows extra read-only lookups and is case-sensitive, while the recall check forbids lookups and ignores case. The session's `success` is the recall check; `scores.session_success` and `score_sessions.py` report BFCL's (the script prints the recall check in its own column).

**Run these tasks with `--long-context`.** Without it the tool outputs are a few dozen characters, so the "burying" turns add almost nothing and recall is trivial. With the `setup.sh` caps, each task has about 42k characters of messages on the ground-truth path. That is an estimate of roughly 20k tokens, not a measurement: the system prompt was about 5.5k tokens on the Pi, and the numeric filler costs about one token per character (the capped `get_stock_info` output is about 7.9k tokens).

These replace the earlier `long_extra_01_binding_card` and `long_extra_02_early_order`, whose checks passed no matter what the model did: the value was already in the starting state, and one prompt typed it for the model.

| Split | Path |
|---|---|
| Train | `data/tasks/train.jsonl` |
| Test (held out) | `data/tasks/test.jsonl` |
| Long extras only | `data/tasks/long_extra.jsonl` |
| Summary | `data/tasks/split_summary.json` |

Regenerate with:

```bash
source .venv/bin/activate
python scripts/prepare_tasks.py
```

---

## 5. Requirements

### 5.1 Hardware

- **This machine:** Raspberry Pi 5 Model B Rev 1.0, 8 GB, 4 cores. `llama.cpp`, the harness, and accuracy scoring all run here.

### 5.2 System packages

Debian / Ubuntu / Raspberry Pi OS:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libcurl4-openssl-dev python3-venv python3-dev
```

### 5.3 Python

- Python 3.10+
- `.venv` — lean harness deps (`requests`, `PyYAML`) + BFCL via submodule path
- `.venv-convert` — GGUF converter (`numpy~=2.2.6`, `torch==2.11.0` CPU)

### 5.4 Submodules (shallow)

| Path | Repository | Role |
|---|---|---|
| `third_party/llama.cpp` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Server, quantize, imatrix, HF→GGUF |
| `third_party/gorilla` | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla) | BFCL (`berkeley-function-call-leaderboard` only) |

### 5.5 Weights

Not in git. Convert locally from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), or download the project GGUFs from [WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine).  
The official GGUF repo ships Q8_0 only — that is **not** the baseline.

---

## 6. Setup

### 6.1 Clone

```bash
git clone --recurse-submodules --shallow-submodules \
  git@github.com:WajahatRiaz/g7a1-ai-edge-devices-project.git
cd g7a1-ai-edge-devices-project
```

If submodules are missing:

```bash
git submodule update --init --depth 1
```

### 6.2 Build toolchains and llama.cpp

```bash
./setup.sh
source .venv/bin/activate
```

What `./setup.sh` does by default:

1. Init submodules if needed  
2. Create `.venv` and install lean harness deps (`requests`, `PyYAML` only)  
3. Build `llama-server`, `llama-cli`, `llama-quantize`, `llama-imatrix`  
4. `.venv-convert` (torch/transformers) is created only when you download or convert weights

### 6.3 Optional: download and convert the model

Weights are opt-in (several GB):

```bash
DOWNLOAD_MODEL=1 ./setup.sh
# or, after a normal setup:
./scripts/download_and_convert_baseline.sh
```

### 6.4 Live demo

The Pi demo page is documented in [ui/README.md](ui/README.md). It runs the final stack, streams the model reply, and shows tool calls plus board metrics. A recording is in [`demo/Screencast from 2026-12-24 19-51-38.webm`](demo/Screencast%20from%202026-12-24%2019-51-38.webm).

On the Pi, from the repository root:

```bash
pkill -f llama-server
.venv/bin/python ui/pi_demo_ui.py
```

Open `http://PI_IP:8000` from a laptop on the same network, or `http://127.0.0.1:8000` on the Pi. The first question prefills about 6,600 tokens and takes a few minutes.

---

## 7. Week 1 workflow

```mermaid
flowchart TD
  A[./setup.sh] --> B[prepare_tasks.py]
  B --> C[download_and_convert_baseline.sh]
  C --> D[llama-server BF16 on the Pi]
  D --> E[run_baseline.sh about 10k tokens]
  E --> F[export_dashboard.sh]
  D --> G[run_test_accuracy.sh optional full test split]
```

### 7.1 Download and convert BF16 GGUF

Preferred (resume-safe): `huggingface_hub` for small files, then `curl -C -` for the ~3.3 GB `model-00001` shard, then convert.

```bash
./scripts/download_and_convert_baseline.sh
```

Manual equivalent:

```bash
mkdir -p models/hf/Qwen3-1.7B

.venv-convert/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-1.7B", local_dir="models/hf/Qwen3-1.7B")
PY

curl -L --retry 50 --retry-all-errors --retry-delay 3 \
  -C - \
  -o models/hf/Qwen3-1.7B/model-00001-of-00002.safetensors \
  "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/model-00001-of-00002.safetensors"

.venv-convert/bin/python third_party/llama.cpp/convert_hf_to_gguf.py \
  models/hf/Qwen3-1.7B \
  --outfile models/qwen3-1.7b-bf16.gguf \
  --outtype bf16
```

Optional: `export HF_TOKEN=...` for higher Hugging Face rate limits.

### 7.2 Serve the baseline

**Memory:** BF16 weights are about 3.8 GB. One server at the PDF baseline **`-c 16384`** (~1.75 GiB KV). **Do not** use 32768 on 8 GB. `-np 1`. Leave `--long-context` off until a short session has been measured. The filler cap in `setup.sh` is what keeps long-context dumps within the **16k–32k session** targets from the PDF.

**Interactive chat (Web UI):** start the server, then open **http://127.0.0.1:8080/** in a browser. The wrapper reads `configs/baseline.yaml` unless you set **`A1_CONFIG`** (Week 2 experiments). Override the GGUF with `MODEL=...` if needed.

```bash
pkill -f llama-server || true
./scripts/start_server.sh
# Week 2 example:
# A1_CONFIG=configs/experiments/prompt_cache.yaml ./scripts/start_server.sh
```

Manual equivalent (BF16 baseline):

```bash
export LD_LIBRARY_PATH="${PWD}/build/llama.cpp/bin:${LD_LIBRARY_PATH:-}"
./build/llama.cpp/bin/llama-server \
  -m models/qwen3-1.7b-bf16.gguf \
  -c 16384 \
  --jinja \
  --webui \
  -t 2 \
  -tb 4 \
  -np 1 \
  --host 127.0.0.1 \
  --port 8080
```

**One-shot prompt (terminal, not multi-turn):** `./scripts/chat_once.sh "your question"` — uses `llama-cli`; this build has no `-cnv` REPL.

### 7.3 Baseline runs

Keep that **single** `llama-server` running. Stack settings: [`configs/baseline.yaml`](configs/baseline.yaml) (BF16, **16k** `-c`, thinking on, temperature 0.6, top-p 0.95, top-k 20, `cache_prompt: false`). The course handout is [docs/Project_Description_AI624_2026.pdf](docs/Project_Description_AI624_2026.pdf) §2.1.

There is **one baseline configuration**; you measure it with **several Pi scenarios** (same weights and client flags each time). Later optimizations change one knob and compare against this stack.

| Scenario | PDF / purpose | Pi script entry |
|----------|----------------|-----------------|
| **session** | Held-out harness, default `--limit 1` (runs before sweep) | `run_baseline.sh --only session` → `run_harness.sh` |
| **characterize** | Task 3 prefill/decode at ≥3 lengths | `run_baseline.sh --only characterize` → `characterize_baseline.sh` |
| **export** | Refresh GitHub Pages data after each measurement step (or alone) | `export_dashboard.sh` via `run_baseline.sh` |
| **Held-out exam** | Full test split (long on Pi) | `./scripts/run_test_accuracy.sh` |

`long_extra_03_fund_after_dump` once processed about 36k tokens at ~1.4 tok/s (~7 h) on BF16 with a stateless client. The default Pi baseline uses one **held-out test** task for harness timing (PDF §2.1 baseline on the test split); use `long_extra` tasks manually when probing 16k–32k sessions. Harness defaults to **no** BFCL long dumps (`--long-context` is opt-in).

#### `pi_scenarios` in `baseline.yaml`

Defaults for `./scripts/run_baseline.sh` live under `pi_scenarios`. Set `enabled: false` to skip a step when you run the script with no CLI overrides:

```yaml
pi_scenarios:
  session:
    enabled: true
    sample_device: true    # wrap in sample_device.sh (power, temp, RSS)
    split: test
    limit: 1               # first task only; optional task_id to pin one id
  characterize:
    enabled: true
    sample_device: true
    lengths: "512,2048,4096"
  export:
    enabled: true
    git_push: true       # commit and push dashboard.json after each export
```

`sample_device: true` archives traces under `results/baseline/history/<timestamp>/`.

Each archive stores a **`stack`** snapshot in `meta.json` (model, weights, context, threads, `cache_prompt`, config name). The dashboard labels and compares runs by that metadata and by date—not by calendar week. When you change the stack (e.g. prompt caching or a new GGUF), use a separate config file, pass `--config` to harness/characterize, and re-export.

#### `run_baseline.sh` flags

```bash
./scripts/run_baseline.sh                              # all scenarios with enabled: true
./scripts/run_baseline.sh --only characterize          # prefill/decode sweep only
./scripts/run_baseline.sh --only session               # harness only (YAML task)
./scripts/run_baseline.sh --only export                # dashboard only
./scripts/run_baseline.sh --only session --only characterize   # no export
./scripts/run_baseline.sh --no-session --only characterize     # explicit skips
./scripts/run_baseline.sh --no-device --only session # harness without power trace
./scripts/run_baseline.sh --only session --limit 1
./scripts/run_baseline.sh --only characterize --lengths 512,2048
./scripts/run_baseline.sh --config configs/baseline.yaml
./scripts/run_baseline.sh --help
```

| Flag | Effect |
|------|--------|
| `--only SCENARIO` | Run only `session`, `characterize`, and/or `export` (repeatable) |
| `--session` / `--no-session` | Force enable or skip session |
| `--characterize` / `--no-characterize` | Force enable or skip sweep |
| `--export` / `--no-export` | Force enable or skip dashboard export |
| `--git-push` / `--no-git-push` | Push `docs/data/dashboard.json` after each export (default from `pi_scenarios.export.git_push`, including `--only` runs) |
| `--no-device` | Do not wrap in `sample_device.sh` |
| `--split`, `--limit`, `--task-id` | Override session split / limit / task |
| `--lengths` | Override characterize prompt lengths |
| `--config` | Alternate baseline YAML |

The script checks `llama-server` health before **session** and **characterize**; **export** needs no server.

#### Typical Pi workflow (separate runs)

```bash
# Terminal 1 — leave running
./scripts/start_server.sh

# Terminal 2 — one scenario at a time
./scripts/run_baseline.sh --only characterize
./scripts/run_baseline.sh --only session
./scripts/run_baseline.sh --only export
```

Logs land under `results/baseline/`. Direct harness or sweep without the baseline driver:

```bash
./scripts/sample_device.sh -- ./scripts/run_harness.sh --split test --task-id multi_turn_long_context_118
./scripts/sample_device.sh -- ./scripts/characterize_baseline.sh --lengths 512,2048,4096
```

#### Full test split on the Pi (optional, long)

```bash
./scripts/run_test_accuracy.sh
# or one task: ./scripts/sample_device.sh -- ./scripts/run_harness.sh --split test --task-id …
```

#### Long HTTP timeouts (Pi BF16 prefill)

Slow turns must not hit the old **3 h** client cap or llama-server’s default **1 h** socket timeout:

| Layer | Setting | Default |
|-------|---------|---------|
| Harness | `client.timeout_s` in `baseline.yaml` | **86400 s** (24 h) |
| Characterize | same via `A1_COMPLETION_TIMEOUT_S` | **86400 s** |
| llama-server | `server.read_write_timeout_s` → `--timeout` | **86400 s** |

`run_baseline.sh` exports `A1_CLIENT_TIMEOUT_S` / `A1_COMPLETION_TIMEOUT_S`.  
`start_server.sh` reads `read_write_timeout_s` from the same YAML.  
Override per run: `export A1_CLIENT_TIMEOUT_S=172800` or `SERVER_TIMEOUT=172800 ./scripts/start_server.sh`.

**Restart llama-server** after changing server timeout values.

#### Pi 5 fan (throttling)

If the fan spins briefly then stops while the chip stays hot, check:

```bash
./scripts/pi_cooling_check.sh
```

When device tree reports `cooling_fan` **disabled**, add these lines under `[pi5]` in `/boot/firmware/config.txt` and **reboot**:

```text
dtparam=cooling_fan=on
dtparam=fan_temp0=45000
dtparam=fan_temp0_hyst=5000
dtparam=fan_temp0_speed=128
```

Use the **4-pin JST** fan header on the Pi 5, not GPIO-only wiring, for the official active cooler.

### 7.4 Quantize only after the baseline is characterized

```bash
./scripts/quantize_weights.sh Q8_0
# or other types, e.g. Q4_K_M
./scripts/quantize_weights.sh Q4_K_M
```

Manual equivalent:

```bash
./build/llama.cpp/bin/llama-quantize \
  models/qwen3-1.7b-bf16.gguf \
  models/qwen3-1.7b-q4_k_m.gguf \
  Q4_K_M
```

### 7.5 Week 2 experiments (prompt cache, FP16, Q8, KV quant)

`start_server.sh` reads the stack from **`A1_CONFIG`** (GGUF path, context, threads, `--cache-type-k` / `--cache-type-v` when set). Example:

```bash
pkill -f llama-server || true
A1_CONFIG=configs/experiments/prompt_cache.yaml ./scripts/start_server.sh
./scripts/run_baseline.sh --config configs/experiments/prompt_cache.yaml
```

Artifact scripts (do not overwrite `models/qwen3-1.7b-bf16.gguf`):

```bash
./scripts/convert_fp16.sh
./scripts/quantize_weights.sh Q8_0
```

Full sequence with prompts between restarts: `./scripts/run_week2.sh` (set `WEEK2_SKIP_CONFIRM=1` in tmux). Experiment YAMLs and order: [configs/experiments/README.md](configs/experiments/README.md).

---

## 8. Measurement notes

**Every change reports:** session success, call validity, per-turn latency (prefill / decode / tool), cold and warm time to first call, peak memory, energy per session, thermal state.

**Dashboard roofline:** `./scripts/export_dashboard.py` attaches a simplified memory- vs compute-bound label per run (`scripts/roofline_model.py`, assumptions in `configs/roofline.yaml`). Sweep runs use the 4096-token characterization row; held-out runs use harness turn medians. GitHub Pages **Roofline** tab (and Overview) has the combined roofline plot for all experiment sweeps; each run tab has a table and binding chips.

`./scripts/sample_device.sh -- <command>` samples the Pi for the whole command and archives the trace under `results/baseline/history/<timestamp>/`. New configs set `device.interval_s` to 2 seconds. Historical dashboard runs used 600 seconds. The sampler sums paired PMIC rails (`vcgencmd pmic_read_adc`), reads `measure_temp` and `get_throttled`, and records `llama-server` peak RSS. Use `throttled_during` for the observed window and `throttled_since_boot` for earlier events.

Manual equivalents:

```bash
vcgencmd pmic_read_adc
vcgencmd measure_temp
vcgencmd get_throttled
```

**Record with every result:**

```bash
git -C third_party/llama.cpp rev-parse HEAD
```

Also record build flags and GGUF formats.

### 8.1 Accuracy: session success and per-turn accuracy

The harness now scores every BFCL task against its ground truth with BFCL's own multi-turn checks (`src/a1_agent/scoring.py`):

- **Session success** (BFCL's definition): after every user turn, the backend state after the model's calls must match the state after the ground-truth calls (`state_checker`), and every ground-truth call result must appear among the model's results so far (`response_checker`). For BFCL tasks this now fills `success` in the session log instead of `null`. Tasks with a custom `success_check` (the `long_extra_*` tasks) still use it.
- **Per-turn accuracy**: the same two checks for each turn, without stopping at the first failure. A turn after a failure is judged on the model's own state, so it can fail because of the earlier mistake; `first_failed_turn` shows where things first went wrong.
- **Call match** (no execution): per turn, do the tool names, and the names plus arguments, match the ground truth (order ignored)? This points at the exact missing or extra call.

A turn whose ground truth is empty is skipped, as BFCL's checker does; a call made there is counted as an `irrelevance_violation` only.

Scoring replays the backends in the mode the session ran in (`long_context` in the log). `run_harness.py` defaults to `--no-long-context`, while BFCL always scores these tasks in long-context mode, so numbers from default runs are not comparable with BFCL leaderboard numbers.

Accuracy does not depend on the machine, only on the GGUF and settings, so it can be measured on a laptop with the same model file while speed, energy and temperature stay on the Pi.

Each session log now also keeps, per request, the parsed `tool_calls` with arguments and `tokens_cached` (llama-server's `timings.cache_n`). `tokens_reprocessed` now comes from `timings.prompt_n` (tokens actually evaluated) instead of the full prompt length. The log also records `long_context`, because scoring must replay the backends in the same mode the session ran in.

Score saved logs offline (no server needed):

```bash
.venv/bin/python scripts/score_sessions.py results/baseline/test --out results/baseline/test/accuracy.json
```

Logs from before this change have no `tool_calls`, so they are reported as not scorable; rerun those sessions to score them.

Tests (no model needed; a scripted client stands in for llama-server):

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests -q
```

---

## 9. Repository layout

```text
setup.sh                              # submodules, venvs, llama.cpp build
requirements.txt                      # lean harness deps
configs/
  tool_subset.json                    # TradingBot + MessageAPI (30 tools)
  baseline.yaml                       # BF16 stack + pi_scenarios defaults
  experiments/                        # Week 2 one-knob YAMLs + README
src/a1_agent/                         # client, parser, backends, harness
scripts/
  start_server.sh                     # llama-server on the Pi
  run_baseline.sh                     # Pi baseline scenarios (session / characterize / export)
  pi_cooling_check.sh                 # Pi 5 fan device-tree / throttling hints
  run_test_accuracy.sh                # full test split on the Pi (device trace)
  sample_device.sh                    # power, temperature, RSS for one command
  export_dashboard.sh                 # results/baseline/history → docs/data
  run_harness.py                      # multi-turn loop vs llama-server
  characterize_baseline.py            # prefill/decode sweep
  prepare_tasks.py                    # BFCL subset + long extras + split
  download_and_convert_baseline.sh    # HF + curl resume + BF16 GGUF
  convert_fp16.sh                     # Week 2 FP16 GGUF (separate file)
  quantize_weights.sh                 # Week 2 llama-quantize wrapper
  run_week2.sh                        # Week 2 experiment batch helper
  read_server_config.py               # env exports for start_server.sh from YAML
data/tasks/                           # train / test / long_extra
docs/
  index.html                          # GitHub Pages dashboard
  Project_Description_AI624_2026.pdf  # course manual
  slides/final_presentation.pptx      # final presentation
  final_report/
    report.pdf                        # IEEE written report
    report.tex                        # report source
ui/
  README.md                           # live demo setup and run notes
  pi_demo_ui.py                       # Pi demo page on port 8000
demo/
  Screencast from 2026-12-24 19-51-38.webm
third_party/llama.cpp                 # inference runtime (submodule)
third_party/gorilla/…                 # BFCL backends (submodule)
build/llama.cpp/bin/                  # llama-server and tools (local)
models/                               # HF weights + GGUF (gitignored)
results/                              # per-run metrics (gitignored)
```

Gitignored: `.venv/`, `.venv-convert/`, `build/`, `models/`, `results/`, `logs/`.
