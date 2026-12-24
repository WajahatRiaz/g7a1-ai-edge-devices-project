# Long Context Tool-Calling Agent

AI624 · AI on Edge Devices · Fall 2026  
**Track A — Project A1** · Group 7 · 8 GB Raspberry Pi 5

**Authors:** Abdullah Qureshi, Fatima Ghazanfer, M. Ali Siddique, Vijay Kumar, and Wajahat Riaz

This project runs Qwen3 on a Raspberry Pi 5 and lets the model call local tools over a long chat. Tool results stay in the context, so later turns can reach tens of thousands of tokens. The agent still has to emit a valid call at the end.

**Report:** [docs/final_report/report.pdf](docs/final_report/report.pdf)  
**Slides:** [docs/slides/final_presentation.pptx](docs/slides/final_presentation.pptx)  
**Demo video:** [demo/Screencast from 2026-12-24 19-51-38.webm](demo/Screencast%20from%202026-12-24%2019-51-38.webm)  
**Dashboard:** [wajahatriaz.github.io/g7a1-ai-edge-devices-project](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/)  
**Models:** [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine)

## Results on the Pi

12 held-out test tasks, 50 user turns (Table VII of the report):

| | BF16 baseline | Q8 + cache | Q4 + filter | Q4 + checker | **Tuned Q4 + checker** |
|---|---|---|---|---|---|
| Correct turns | 29 (58%)¹ | 37 (74%) | 30 (60%) | 41 (82%) | **46 (92%)** |
| Time, 12 tasks | – | 4.76 h | 4.13 h | 4.18 h | 4.88 h |
| Energy, 12 tasks | – | 106.1 kJ | 99.7 kJ | 101.0 kJ | 117.6 kJ |
| Task 118 alone | 758 min, 310.9 kJ | 30.9 min, 11.2 kJ | 19.7 min, 8.5 kJ | 18.4 min, 7.8 kJ | 25.2 min, 10.7 kJ |
| Peak memory, task 118 | 5.69 GiB | 4.95 GiB | 3.87 GiB | 3.86 GiB | 3.93 GiB |

¹ Scored on Colab with the identical BF16 file; the full BF16 test split would take days on the Pi.

## 1. Setup

On Raspberry Pi OS, install the build tools, clone the repo, and build:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libcurl4-openssl-dev python3-venv python3-dev

git clone --recurse-submodules --shallow-submodules \
  git@github.com:WajahatRiaz/g7a1-ai-edge-devices-project.git
cd g7a1-ai-edge-devices-project
./setup.sh
```

`./setup.sh` initializes the submodules, creates `.venv` and builds `llama-server`, `llama-cli`, `llama-quantize` and `llama-imatrix` into `build/llama.cpp/bin/`. Model files stay out of git. Download the GGUFs from the models link above into `models/` and check them against its `SHA256SUMS`:

```bash
.venv/bin/pip install huggingface_hub
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
for name in ["qwen3-1.7b-tools-q4_k_m_imatrix.gguf", "qwen3-1.7b-q8_0.gguf", "SHA256SUMS"]:
    hf_hub_download("WajahatRiaz/g7a1-machine", name, local_dir="models")
PY
(cd models && sha256sum -c --ignore-missing SHA256SUMS)
```

The live demo needs:

```text
models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf
```

## 2. Run the demo

On the Pi, from the repository root:

```bash
pkill -f llama-server
.venv/bin/python ui/pi_demo_ui.py
```

Open `http://PI_IP:8000` from a laptop on the same network. The first question reads about 6,600 tokens and takes a few minutes. Later questions reuse the prompt cache.

More demo notes are in [ui/README.md](ui/README.md). A second chat page with Pi metrics runs the same stack on port 8090: `./scripts/start_live_dashboard.sh` (`scripts/live_dashboard.py`, config [`ft_q4_checker_demo.yaml`](configs/experiments/ft_q4_checker_demo.yaml)).

## 3. Run a measured session

Start the server in one terminal, then run the harness in another:

```bash
./scripts/start_server.sh
./scripts/run_baseline.sh --only session
./scripts/run_baseline.sh --only export
```

The default stack is in [`configs/baseline.yaml`](configs/baseline.yaml). Experiment stacks are in [`configs/experiments/`](configs/experiments/). Pick one with `A1_CONFIG=<yaml> ./scripts/start_server.sh` and `--config <yaml>`. Results land in `results/`. The dashboard reads `docs/data/dashboard.json`.

## 4. Reproduce the reported results

Every Pi run was wrapped in `./scripts/sample_device.sh -- <command>`, which samples power, temperature, throttling and `llama-server` memory every 2 s and archives the run under `results/baseline/history/`. Start `llama-server` with the same config first (`A1_CONFIG=<yaml> ./scripts/start_server.sh`); `run_checker.py` starts its own.

| Result in the report | Command on the Pi | Pi time |
|---|---|---|
| BF16 baseline, task 118 | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --split test --limit 1` | 12.6 h |
| Any stack on task 118 | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config configs/experiments/<stack>.yaml --split test --limit 1` | 18 min to hours |
| Prefill/decode sweeps | `./scripts/sample_device.sh -- ./scripts/characterize_baseline.sh --config <yaml> --lengths 512,2048,4096` | – |
| Q8 + cache, 12 tasks | `./scripts/sample_device.sh -- ./scripts/run_harness.sh --config configs/experiments/q8_prompt_cache.yaml --split test` | 4.8 h |
| Q4 + filter, 12 tasks | same with the Q4 config below, `--seed 1` | 4.1 h |
| Q4 + checker, 12 tasks | same with the Q4 + checker config below, `--seed 1` | 4.2 h |
| **Tuned Q4 + checker, 12 tasks** | `./scripts/sample_device.sh -- .venv/bin/python scripts/run_checker.py --split test --setups ft_q4_checker_nudge --seeds 1 --workers 1 --out results/checker_r4_pi_test` | 4.9 h |
| Cold and warm first call | `.venv/bin/python scripts/measure_cold_warm.py --base-url http://127.0.0.1:8080 --length 2048 -o <out.json>` | minutes |

The two Q4 configs are [`ft_q4_checker_demo.yaml`](configs/experiments/ft_q4_checker_demo.yaml) with `gguf: models/qwen3-1.7b-q4_k_m_imatrix.gguf`; for "Q4 + filter" also set `rules`, `checker` and `nudge` to `false`.

Accuracy depends only on the GGUF and the settings, so the multi-seed accuracy tests ran on Colab and a laptop with the same llama.cpp commit:

| Result in the report | Command |
|---|---|
| Colab accuracy per stack (Appendix B) | `python scripts/run_harness.py --config <yaml> --split test` |
| Context policy, pruning, imatrix | `python scripts/run_local_tasks.py 3e 7 6 5b` |
| Thinking limits | `python scripts/run_thinking_limits.py` |
| Rules, checker and retry | `python scripts/run_checker.py --split train`, then `--split test --setups q8_checker_nudge` |
| Fine-tuned Q4 + checker | `python scripts/run_checker.py --split train --setups ft_q4_checker_nudge --out results/checker_r4` |

The model files can also be rebuilt instead of downloaded:

| File | Command |
|---|---|
| BF16 | `./scripts/download_and_convert_baseline.sh` (from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)) |
| FP16 | `./scripts/convert_fp16.sh` |
| Q8_0, Q4_K_M | `./scripts/quantize_weights.sh Q8_0`, `./scripts/quantize_weights.sh Q4_K_M` |
| imatrix and imatrix Q4 | `./scripts/build_imatrix.sh` (train traces only) |
| Tuned Q4 | `scripts/make_finetune_tasks.py --count 600 --seed 2026`, `scripts/collect_finetune.py`, `scripts/finetune_lora.py --epochs 2 --batch 8 --lr 2e-4 --rank 16` (GPU), then convert `models/hf/Qwen3-1.7B-tools` with `third_party/llama.cpp/convert_hf_to_gguf.py` and quantize to Q4_K_M with the imatrix |

Report tables and figures are built from `docs/data/`:

```bash
python docs/final_report/scripts/build_assets.py   # needs matplotlib
cd docs/final_report && tectonic report.tex        # or: latexmk -pdf report.tex
```

## 5. Versions, build flags and settings

| | |
|---|---|
| Board | Raspberry Pi 5, 8 GB, 4 cores, active cooler |
| llama.cpp | submodule `third_party/llama.cpp`, commit `d1eb0debaddc9f9246ee884653ee3a7764f60b77` |
| BFCL (Gorilla) | submodule `third_party/gorilla`, commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| Build flags (`setup.sh`) | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=ON` |
| Python | 3.10+; `.venv`: `requests>=2.31`, `PyYAML>=6.0`; `.venv-convert`: `numpy~=2.2.6`, `torch==2.11.0` (CPU) |
| Model | Qwen3-1.7B; file hashes in `SHA256SUMS` on Hugging Face and Table XV of the report |
| Server | `-c 16384`, `-np 1`, `--jinja`, 4 threads, cores 0–3 for the final stacks, `--flash-attn auto` |
| Sampling | temperature 0.6, top-p 0.95, top-k 20, `max_tokens` 2048, thinking on |
| Baseline | BF16, `cache_prompt: false`, full history resent each turn, all 30 tool schemas in the system prompt |
| Final stack | tuned Q4_K_M with our imatrix, prompt cache, long-context tools, tool-output filter at 4,000 characters, prompt rules, call checker and one retry |

## 6. Tests

These tests do not need a model. `pytest.ini` limits collection to `tests/`:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

## 7. Where things live

| Path | What it is |
|---|---|
| `src/a1_agent/` | Client, tools, output filter, checker, and scoring |
| `scripts/` | Server, harness, measurement, experiment, fine-tuning, and export helpers |
| `configs/` | Baseline and experiment settings (`experiments/README.md` lists them) |
| `data/tasks/` | Train, test, long extra, demo, and fine-tuning tasks |
| `tests/` | Tests that need no model |
| `ui/` | Live demo page |
| `demo/` | Demo recording |
| `docs/final_report/` | Written report, its source, tables, figures, and build script |
| `docs/slides/` | Final presentation |
| `docs/data/` | Archived measurements for the dashboard and report |
| `third_party/` | llama.cpp and Gorilla (BFCL) submodules |
| `models/` | GGUF files, downloaded locally |
| `results/` | Per-run logs, created locally |
