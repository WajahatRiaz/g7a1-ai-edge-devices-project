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

`./setup.sh` creates `.venv` and builds `llama-server`. Model files stay out of git. Download the GGUFs from the models link above into `models/`. The live demo needs:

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

More demo notes are in [ui/README.md](ui/README.md).

## 3. Run a measured session

Start the server in one terminal, then run the harness in another:

```bash
./scripts/start_server.sh
./scripts/run_baseline.sh --only session
./scripts/run_baseline.sh --only export
```

The default stack is in [`configs/baseline.yaml`](configs/baseline.yaml). Experiment stacks are in [`configs/experiments/`](configs/experiments/). Results land in `results/`. The dashboard reads `docs/data/dashboard.json`.

## 4. Tests

These tests do not need a model:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests -q
```

## 5. Where things live

| Path | What it is |
|---|---|
| `src/a1_agent/` | Client, tools, checker, and scoring |
| `scripts/` | Server, harness, measurement, and export helpers |
| `configs/` | Baseline and experiment settings |
| `data/tasks/` | Train, test, and long extra tasks |
| `ui/` | Live demo page |
| `docs/final_report/` | Written report |
| `docs/slides/` | Final presentation |
| `docs/data/` | Archived measurements for the dashboard and report |
| `models/` | GGUF files, downloaded locally |
| `results/` | Per-run logs, created locally |
