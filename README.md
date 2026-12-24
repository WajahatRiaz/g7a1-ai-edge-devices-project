# Long Context Tool-Calling Agent

AI624 · AI on Edge Devices · Fall 2026  
**Track A — Project A1** · Group 7 · 8 GB Raspberry Pi 5

On-device multi-turn tool calling with Qwen3-1.7B through [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`. Sessions grow to tens of thousands of tokens as tool outputs are appended, and the agent must still make a valid call at the end. Every token is processed on the Pi.

| | |
|---|---|
| **Report** | [final_report/report.pdf](final_report/report.pdf) (source, tables, figures and build script in [final_report/](final_report/)) |
| **Slides** | [final_report/slides/final_presentation.pptx](final_report/slides/final_presentation.pptx) |
| **Model files** | [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine) (every GGUF used in the report, with `SHA256SUMS`) |
| **Dashboard** | [wajahatriaz.github.io/g7a1-ai-edge-devices-project](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/) (29 archived Pi runs) |
| **Live demo UI** | [ui/README.md](ui/README.md) |
| **Course handout** | [docs/Project_Description_AI624_2026.pdf](docs/Project_Description_AI624_2026.pdf) |

## Table of contents

1. [Overview and results](#1-overview-and-results)
2. [Quick start](#2-quick-start)
3. [Reproducing the reported results](#3-reproducing-the-reported-results)
4. [Versions, build flags and settings](#4-versions-build-flags-and-settings)
5. [System diagram](#5-system-diagram)
6. [Tool subset and tasks](#6-tool-subset-and-tasks)
7. [Requirements](#7-requirements)
8. [Setup in detail](#8-setup-in-detail)
9. [Running the baseline and the experiments](#9-running-the-baseline-and-the-experiments)
10. [Measurement notes](#10-measurement-notes)
11. [Repository layout](#11-repository-layout)

---

## 1. Overview and results

| | |
|---|---|
| **Runtime** | `llama.cpp` / `llama-server` (every token on device) |
| **Model family** | Qwen3-1.7B, full attention in every layer |
| **Baseline** | BF16 weights, `cache_prompt: false`, thinking on, **16k** cache (`-c 16384`). **32k** does not fit 8 GB with BF16 weights. |
| **Tools** | 30 BFCL multi-turn functions (TradingBot 20 + MessageAPI 10), long-context mode |
| **Held-out set** | 12 test tasks, 50 user turns ([data/tasks/test.jsonl](data/tasks/test.jsonl)) |

### Final results on the Pi (12 test tasks, Table VII of the report)

| | BF16 baseline | Q8 + cache | Q4 + filter | Q4 + checker | **Tuned Q4 + checker** |
|---|---|---|---|---|---|
| Correct turns (of 50) | 29 (58%)¹ | 37 (74%) | 30 (60%) | 41 (82%) | **46 (92%)** |
| Sessions with every turn correct | 3¹ | 5 | 3 | 7 | **9** |
| Total time, 12 tasks | – | 4.76 h | 4.13 h | 4.18 h | 4.88 h |
| Energy, 12 tasks | – | 106.1 kJ | 99.7 kJ | 101.0 kJ | 117.6 kJ |
| Task 118 alone (fresh server) | 758 min, 310.9 kJ | 30.9 min, 11.2 kJ | 19.7 min, 8.5 kJ | 18.4 min, 7.8 kJ | 25.2 min, 10.7 kJ |
| Peak memory, task 118 | 5.69 GiB | 4.95 GiB | 3.87 GiB | 3.86 GiB | 3.93 GiB |

¹ BF16 accuracy was scored on Colab with the identical weight file; a full BF16 test split on the Pi would take days.

Each change was applied on top of the last kept configuration and marked **kept** or **discarded**; the full lineage, including discarded steps (FP16, KV quantization, layer pruning, thinking limits), is in the report.

### Baseline rules (before any optimization)

- Qwen3-1.7B in BF16, 16k context
- Stateless client: full history resent every turn, prefix caching **off** (`cache_prompt: false`, because `llama-server` caches prefixes by default)
- All tool schemas in the system prompt
- Thinking on (the Qwen chat-template default), with Qwen's thinking-mode sampling: temperature 0.6, top-p 0.95, top-k 20
- Flash attention left at llama-server's default, `--flash-attn auto`

### Project status

| Milestone | Due | Status |
|---|---|---|
| Week 1 presentation: tool subset, traces, harness, baseline characterization | 29 Nov 2026 | Done |
| Week 2 presentation: prompt caching, FP16, Q8, Q4, KV quantization | 6 Dec 2026 | Done |
| Final presentation, live demo, viva | 18–20 Dec 2026 | Done ([slides](final_report/slides/final_presentation.pptx), [demo UI](ui/)) |
| Code and report | 24 Dec 2026 | Done ([report](final_report/report.pdf)) |

---

## 2. Quick start

On a Raspberry Pi 5 (8 GB) with Raspberry Pi OS 64-bit. The same steps work on any Linux machine for accuracy runs; speed, energy and temperature are only meaningful on the Pi.

```bash
# 1. System packages
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libcurl4-openssl-dev python3-venv python3-dev

# 2. Code, submodules, .venv and the llama.cpp build (pinned commit, see section 4)
git clone --recurse-submodules --shallow-submodules \
  https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project.git
cd g7a1-ai-edge-devices-project
./setup.sh
source .venv/bin/activate

# 3. Model files (not in git). Either download the exact files used in the report ...
.venv/bin/pip install huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download
for name in ["qwen3-1.7b-q8_0.gguf", "qwen3-1.7b-tools-q4_k_m_imatrix.gguf", "SHA256SUMS"]:
    hf_hub_download("WajahatRiaz/g7a1-machine", name, local_dir="models")
PY
(cd models && sha256sum -c --ignore-missing SHA256SUMS)
# ... or rebuild them from Qwen/Qwen3-1.7B (section 3.3)

# 4a. Chat with the Q8 + prompt cache stack in llama-server's web UI (http://127.0.0.1:8080)
./scripts/start_final_stack.sh

# 4b. Or run the live demo UI with the final stack (tuned Q4 + checker), see ui/README.md
.venv/bin/python ui/pi_demo_ui.py --cores 0-3   # open http://<pi-address>:8000

# 5. Tests (no model needed)
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

---

## 3. Reproducing the reported results

All Pi runs were wrapped in `./scripts/sample_device.sh -- <command>`, which samples power, temperature, throttling and `llama-server` memory for the whole command and archives the run under `results/baseline/history/<timestamp>/`. `results/` is gitignored; the archived Pi runs are exported to [docs/data/dashboard.json](docs/data/dashboard.json) by `./scripts/export_dashboard.sh`, and the report is built from that file.

Start `llama-server` with the matching config first (`A1_CONFIG=<yaml> ./scripts/start_server.sh`), except for `run_checker.py`, `run_local_tasks.py` and `run_thinking_limits.py`, which start and stop their own servers.

### 3.1 Pi results

| Report result | Config | Command (from the repo root, on the Pi) | Pi time |
|---|---|---|---|
| BF16 baseline, task 118 (Table V) | [configs/baseline.yaml](configs/baseline.yaml) | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --split test --limit 1` | 12.6 h |
| Each stack on task 118 (Tables V, VII) | `configs/experiments/<stack>.yaml` | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config configs/experiments/<stack>.yaml --split test --limit 1` | 18 min to hours |
| Prefill/decode sweeps (Table IX) | same | `./scripts/sample_device.sh -- ./scripts/characterize_baseline.sh --config <yaml> --lengths 512,2048,4096` | – |
| Q8 + cache, 12 test tasks (Table VII) | [q8_prompt_cache.yaml](configs/experiments/q8_prompt_cache.yaml) | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config configs/experiments/q8_prompt_cache.yaml --split test` | 4.8 h |
| Q4 + filter, 12 test tasks | Q4 config, section 3.2 | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config <q4_filter.yaml> --split test --seed 1` | 4.1 h |
| Q4 + checker, 12 test tasks | Q4 config + checker, section 3.2 | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config <q4_checker.yaml> --split test --seed 1` | 4.2 h |
| **Tuned Q4 + checker (final system)** | built by the script | `./scripts/sample_device.sh -- python scripts/run_checker.py --split test --setups ft_q4_checker_nudge --seeds 1 --workers 1 --out results/checker_r4_pi_test` | 4.9 h |
| Cold and warm time to first call | any | `python scripts/measure_cold_warm.py --base-url http://127.0.0.1:8080 --length 2048 -o <out.json>` | minutes |
| Full test split with device log, any stack | any | `CONFIG=<yaml> ./scripts/run_test_accuracy.sh` | hours |

Stack names for task 118: `prompt_cache` (BF16 + cache), `fp16_weights`, `weight_q8_0`, `q8_prompt_cache`, `kv_q8_0`, `kv_q8_prompt_cache`, `q8_cache_kv_k_q8_v_q4`, `q4_k_m`, `q4_k_m_imatrix`, `thinking_off_q8_cache` (all in [configs/experiments/](configs/experiments/), described in its [README](configs/experiments/README.md)).

### 3.2 The Q4 configs used on the Pi

The two Q4 12-task runs used configs that were written on the Pi and are not in git. To recreate them, copy [configs/experiments/q8_prompt_cache.yaml](configs/experiments/q8_prompt_cache.yaml) and change only these keys:

```yaml
gguf: models/qwen3-1.7b-q4_k_m_imatrix.gguf   # from the Hugging Face repo
context_size: 16384
context_size_max: 16384
server:
  threads: 4
client:
  cache_prompt: true
  long_context: true
  context_policy: filter     # keep the useful part of each tool output
  output_budget: 4000        # characters per tool output
  # for "Q4 + checker" also add:
  rules: true
  checker: true
  nudge: true
```

Thinking stays on and the tool schemas stay in the system prompt, as in the parent config.

### 3.3 Model files

Download them from [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine) and check them with its `SHA256SUMS` (Table XV of the report lists the hashes), or rebuild them:

| File | Command |
|---|---|
| `qwen3-1.7b-bf16.gguf` | `./scripts/download_and_convert_baseline.sh` (Qwen/Qwen3-1.7B → BF16 GGUF) |
| `qwen3-1.7b-f16.gguf` | `./scripts/convert_fp16.sh` |
| `qwen3-1.7b-q8_0.gguf`, `qwen3-1.7b-q4_k_m.gguf` | `./scripts/quantize_weights.sh Q8_0`, `./scripts/quantize_weights.sh Q4_K_M` |
| `qwen3-1.7b.imatrix.gguf` and the imatrix Q4 | `./scripts/build_imatrix.sh` (train traces only; corpus from `scripts/build_imatrix_corpus.py`) |
| `qwen3-1.7b-tools-q4_k_m_imatrix.gguf` (tuned) | `python scripts/make_finetune_tasks.py --count 600 --seed 2026`, then `python scripts/collect_finetune.py`, then `python scripts/finetune_lora.py --epochs 2 --batch 8 --lr 2e-4 --rank 16` (GPU, about 20 min); convert the merged model in `models/hf/Qwen3-1.7B-tools` with `third_party/llama.cpp/convert_hf_to_gguf.py` and quantize it to Q4_K_M with the imatrix |

### 3.4 Host accuracy runs (Colab and laptop)

Accuracy depends only on the GGUF and the settings, so the multi-seed accuracy tests ran on a host with the same llama.cpp commit. Times there are host times, not Pi times.

| Report result | Command |
|---|---|
| Colab T4 accuracy per stack (Appendix B) | `python scripts/run_harness.py --config <yaml> --split test`, steps in [docs/host_accuracy.md](docs/host_accuracy.md) |
| Context policy, pruning, imatrix (tasks 3e, 7, 6, 5b) | `python scripts/run_local_tasks.py 3e 7 6 5b` |
| Thinking limits | `python scripts/run_thinking_limits.py` |
| Rules, checker and retry (develop on train) | `python scripts/run_checker.py --split train` |
| Checker on the test split | `python scripts/run_checker.py --split test --setups q8_checker_nudge` |
| Fine-tuned Q4 + checker (train) | `python scripts/run_checker.py --split train --setups ft_q4_checker_nudge --out results/checker_r4` |

Results and notes for these runs are in [docs/local_results.md](docs/local_results.md).

### 3.5 Report, figures and dashboard

```bash
python final_report/scripts/build_assets.py   # tables and figures from docs/data and docs/plots (needs matplotlib)
cd final_report && tectonic report.tex        # or: latexmk -pdf report.tex
./scripts/export_dashboard.sh                 # results/baseline/history → docs/data/dashboard.json
python scripts/pareto_12test.py               # Pareto plots of the 12-task runs
python scripts/energy_per_token.py            # energy per token
python scripts/corr_length_energy.py          # session length against energy
```

---

## 4. Versions, build flags and settings

| | |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.0, 8 GB, 4 Cortex-A76 cores, official active cooler |
| llama.cpp | submodule `third_party/llama.cpp`, commit `d1eb0debaddc9f9246ee884653ee3a7764f60b77` |
| BFCL (Gorilla) | submodule `third_party/gorilla`, commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| Build flags (`setup.sh`) | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=ON` |
| Python | 3.10+; `.venv`: `requests>=2.31`, `PyYAML>=6.0` ([requirements.txt](requirements.txt)); `.venv-convert`: `numpy~=2.2.6`, `torch==2.11.0` (CPU) |
| Model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B); our GGUFs on [Hugging Face](https://huggingface.co/WajahatRiaz/g7a1-machine) |
| Server | `-c 16384`, `-np 1`, `--jinja`, 4 threads (`-t 4 -tb 4`), pinned to cores 0–3 for the final stacks, `--flash-attn auto`, timeout 86400 s |
| Sampling | temperature 0.6, top-p 0.95, top-k 20, `max_tokens` 2048, thinking on |
| Client | schemas in the system prompt and in the `tools` field, `tool_choice: auto`; `cache_prompt` false for the baseline, true from "Q8 + cache" on |
| Final stack | tuned Q4_K_M with our train imatrix, prompt cache, long-context backends, `context_policy: filter` with `output_budget: 4000`, prompt rules, call checker and one retry (`rules`, `checker`, `nudge`) |
| Device sampling | `vcgencmd pmic_read_adc` (paired rails, V × A), `measure_temp`, `get_throttled`, `llama-server` RSS, every 2 s |

Every archived run stores its stack (model, weights, context, threads, `cache_prompt`, config name) in `meta.json`, and the dashboard shows it. Record the llama.cpp commit with every new result:

```bash
git -C third_party/llama.cpp rev-parse HEAD
```

---

## 5. System diagram

Each user turn: the model emits a tool call → the tool runs locally via BFCL backends → the result is appended to the chat context → the model continues.

```mermaid
flowchart LR
  U[User turn] --> H[Harness]
  H --> S[llama-server<br/>Qwen3 on the Pi]
  S --> C{Tool call?}
  C -->|yes| K[Checker<br/>stop and retry invalid calls]
  K --> T[BFCL backend<br/>TradingBot / MessageAPI]
  T --> F[Output filter]
  F --> H
  C -->|no| D[End of turn]
  P[vcgencmd sampler] --> R[Dated history]
  H --> R
  R --> G[GitHub Pages dashboard]
```

The sampler runs beside the harness for the whole command. The baseline client resends the full history on every turn and sets `cache_prompt: false`.

Improvement lineage (kept and discarded steps, same held-out split):

```mermaid
flowchart TD
  B[Baseline BF16<br/>cache_prompt=false] --> R[Runtime: threads, prompt cache]
  R --> Q[Weight + KV quantization]
  Q --> F[Further compression: imatrix, pruning]
  F --> X[Context management: output filter]
  X --> A[Accuracy: rules, checker, fine-tuning]
  A --> I[Integration / live demo]
```

---

## 6. Tool subset and tasks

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

## 7. Requirements

### 7.1 Hardware

- **This machine:** Raspberry Pi 5 Model B Rev 1.0, 8 GB, 4 cores. `llama.cpp`, the harness, and accuracy scoring all run here.

### 7.2 System packages

Debian / Ubuntu / Raspberry Pi OS:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libcurl4-openssl-dev python3-venv python3-dev
```

### 7.3 Python

- Python 3.10+
- `.venv` — lean harness deps (`requests`, `PyYAML`) + BFCL via submodule path
- `.venv-convert` — GGUF converter (`numpy~=2.2.6`, `torch==2.11.0` CPU)

### 7.4 Submodules (shallow)

| Path | Repository | Role |
|---|---|---|
| `third_party/llama.cpp` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Server, quantize, imatrix, HF→GGUF |
| `third_party/gorilla` | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla) | BFCL (`berkeley-function-call-leaderboard` only) |

### 7.5 Weights

Not in git. Download our GGUFs from [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine), or convert them locally from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (section 3.3).  
The official GGUF repo ships Q8_0 only — that is **not** the baseline.

---

## 8. Setup in detail

### 8.1 Clone

```bash
git clone --recurse-submodules --shallow-submodules \
  git@github.com:WajahatRiaz/g7a1-ai-edge-devices-project.git
cd g7a1-ai-edge-devices-project
```

If submodules are missing:

```bash
git submodule update --init --depth 1
```

### 8.2 Build toolchains and llama.cpp

```bash
./setup.sh
source .venv/bin/activate
```

What `./setup.sh` does by default:

1. Init submodules if needed  
2. Create `.venv` and install lean harness deps (`requests`, `PyYAML` only)  
3. Build `llama-server`, `llama-cli`, `llama-quantize`, `llama-imatrix`  
4. `.venv-convert` (torch/transformers) is created only when you download or convert weights

### 8.3 Optional: download and convert the model

Weights are opt-in (several GB):

```bash
DOWNLOAD_MODEL=1 ./setup.sh
# or, after a normal setup:
./scripts/download_and_convert_baseline.sh
```

---

## 9. Running the baseline and the experiments

```mermaid
flowchart TD
  A[./setup.sh] --> B[prepare_tasks.py]
  B --> C[download_and_convert_baseline.sh]
  C --> D[llama-server BF16 on the Pi]
  D --> E[run_baseline.sh about 10k tokens]
  E --> F[export_dashboard.sh]
  D --> G[run_test_accuracy.sh optional full test split]
```

### 9.1 Download and convert BF16 GGUF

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

### 9.2 Serve the baseline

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

### 9.3 Baseline runs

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

When device tree reports `cooling_fan` **disabled**, add the lines in [docs/pi5-active-cooler.snippet](docs/pi5-active-cooler.snippet) under `[pi5]` in `/boot/firmware/config.txt` and **reboot**. Use the **4-pin JST** fan header on the Pi 5, not GPIO-only wiring, for the official active cooler.

### 9.4 Quantize only after the baseline is characterized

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

### 9.5 Week 2 experiments (prompt cache, FP16, Q8, KV quant)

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

## 10. Measurement notes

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

### 10.1 Accuracy: session success and per-turn accuracy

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

Tests (no model needed; a scripted client stands in for llama-server). `pytest.ini` limits collection to `tests/`, so the submodules' own tests are not collected:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

---

## 11. Repository layout

```text
README.md                             # this file
setup.sh                              # submodules, .venv, llama.cpp build
requirements.txt                      # lean harness deps (requests, PyYAML)
pytest.ini                            # pytest collects tests/ only
configs/
  tool_subset.json                    # TradingBot + MessageAPI (30 tools)
  baseline.yaml                       # BF16 stack + pi_scenarios defaults
  final.yaml                          # named stack variants for scripts/final_runs.py
  roofline.yaml                       # roofline assumptions for the dashboard
  experiments/                        # one-knob stack YAMLs (prompt cache, FP16, Q8, Q4, KV, thinking off) + README
src/a1_agent/
  client.py                           # llama-server client
  harness.py                          # multi-turn loop, logging, output policy
  backends.py                         # BFCL backends (long-context mode)
  reference.py                        # replay of known turns (fine-tuning traces, isolated turns)
  parse.py, schemas.py                # tool-call parsing, tool schemas
  context.py                          # how tool outputs are rendered (context_policy: legacy, full, filter)
  checker.py                          # prompt rules, call checker and retry
  scoring.py                          # BFCL session and per-turn accuracy
scripts/
  start_server.sh, start_final_stack.sh   # llama-server from a stack YAML
  run_harness.sh / run_harness.py     # run tasks against llama-server
  run_test_accuracy.sh                # full test split on the Pi (device trace)
  characterize_baseline.sh / .py      # prefill/decode sweep
  sample_device.sh / .py              # power, temperature, throttling, RSS for one command
  measure_cold_warm.py                # cold and warm time to first call
  run_checker.py                      # rules, checker, retry and the final system
  run_local_tasks.py                  # context policy, pruning, imatrix (host)
  run_thinking_limits.py              # thinking limits (host)
  make_finetune_tasks.py, collect_finetune.py, finetune_lora.py   # fine-tuning
  build_imatrix_corpus.py, build_imatrix.sh, prune_layers.py, build_pruned.sh
  download_and_convert_baseline.sh, convert_fp16.sh, quantize_weights.sh
  export_dashboard.sh / .py           # results/baseline/history → docs/data/dashboard.json
  pareto_12test.py, energy_per_token.py, corr_length_energy.py    # analysis plots
  agent_cli.py, demo.sh, demo_short.sh, run_live_demo.sh          # terminal demo
  run_week2*.sh, week2_*.sh, run_task*.sh, phase_a2_*.sh          # one-off drivers kept for the record
ui/
  pi_demo_ui.py                       # browser demo UI for the Pi
  README.md                           # how to set it up and run it on the Pi
final_report/
  report.pdf, report.tex              # final report
  scripts/build_assets.py             # builds tables/ and figures/ from docs/data
  data/, tables/, figures/            # generated inputs of the report
  slides/final_presentation.pptx      # final presentation
tests/                                # pytest suite, no model needed
data/tasks/                           # train / test / long_extra / demo / fine-tuning tasks
docs/
  data/                               # dashboard.json and host results used by the report
  plots/, figures/                    # analysis plots
  local_results.md, host_accuracy.md  # host experiments and how to rerun them
  task3b_3c_memory_bandwidth.md       # memory and bandwidth analysis
  Presentation.md, checklist.md       # earlier talk notes and handout checklist
  paper/                              # earlier draft of the paper
  index.html                          # GitHub Pages dashboard
  Project_Description_AI624_2026.pdf  # course handout
third_party/llama.cpp                 # inference runtime (submodule)
third_party/gorilla                   # BFCL backends (submodule)
build/llama.cpp/bin/                  # llama-server and tools (local, gitignored)
models/                               # HF weights + GGUF (gitignored)
results/                              # per-run logs (gitignored)
```

Gitignored: `.venv/`, `.venv-convert/`, `build/`, `models/`, `results/`, `logs/`.
