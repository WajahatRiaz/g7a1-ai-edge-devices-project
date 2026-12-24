# Long Context Tool-Calling Agent

AI624 · AI on Edge Devices · Fall 2026  
Track A — Project A1 · 8 GB Raspberry Pi 5

Wajahat Riaz  
**20 Dec 2026** (final talk / viva) · draft report **24 Dec 2026**

Live charts: [wajahatriaz.github.io/g7a1-ai-edge-devices-project](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/)  
How to run it: [README.md](../README.md)  
Report: [final_report/report.pdf](final_report/report.pdf)  
Models: [huggingface.co/WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine)  
Course handout: [Project_Description_AI624_2026.pdf](Project_Description_AI624_2026.pdf)  
**Handout checklist:** [complete table below](#handout-checklist-status--metrics--effort--target) · short index: [checklist.md](checklist.md)

This document is the **single narrative** for the course: hardware, software, measurements, what we kept, what we threw away, the **final demo**, and what stays for the **written report**. Parts 1–2 are setup; Part 3 is the experiment; the [story section](#story-for-the-final-talk-20-dec-2026) is what to say in the room; the [checklist](#handout-checklist-status--metrics--effort--target) is the rubric map.

**Where we are (20 Dec 2026):**

| Phase | Status |
|-------|--------|
| Week 1 characterize BF16 on Pi | **Done** — harness task 118 + 512/2048/4096 sweep |
| Week 2 one-knob optimizations | **Done** — primary stack **Q8 + prompt cache** (~31 min on task 118) |
| **3f** 12-test accuracy | **Done** — BF16 **25% / 58%**; Q8+cache Pi **50% / 74%**; fine-tuned Q4 + filter + checker Pi **75% / 92%** |
| Week 3 integration **8a–8c** | **Done** — final stack, viva harness, cold/warm latency |
| Task **6** compression, **7** context | **Report scope** — optional Pi squeeze before 24 Dec |

---

## Part 1. Hardware setup

### The board

The computer under test is a **Raspberry Pi 5 Model B Rev 1.0**. A Raspberry Pi is a small single-board computer, about the size of a deck of cards. "8 GB" is the working memory (RAM). A laptop often has 16 GB or more. This board has 4 processor cores (ARM Cortex-A76). Its name on the network is `g7a1-machine`. It runs Raspberry Pi OS, kernel `6.18.60+rpt-rpi-2712`.

There is no separate graphics card and no external power meter. The model runs on the Pi's own processor. Watts, degrees, and the "am I going too slow to stay cool?" flag are read from chips already on the board, with a Raspberry Pi command called `vcgencmd`.

| What we read | Command | Plain meaning |
|---|---|---|
| Power | `vcgencmd pmic_read_adc` | Voltage times current on each supply rail that reports both. Historical interval 600 s, final configuration 2 s |
| Temperature | `vcgencmd measure_temp` | Degrees Celsius of the main chip |
| Throttle | `vcgencmd get_throttled` | Whether the chip has cut its own speed |

**Throttling** is the board protecting itself. When the chip gets too hot it lowers the clock. It can sit near 95°C, draw only a few watts, and get less work done per second. A speed measured in that state is a hot-board speed.

Rails named `EXT5V` and `BATT` report a voltage and no current. They are left out of the watt sum. A watt figure needs both voltage and current.

This repository is **Pi-only**: inference, harness sessions, accuracy scoring, and device metrics all run on the Raspberry Pi 5. The course PDF permits scoring on another machine; this project does not use that path.

### What has to fit in 8 GB

The model file is about 3.8 GB and stays in memory the whole time. On top of that, the model keeps notes for every piece of the chat it has read. Those notes are the **KV cache**. They grow with the chat and live in the same 8 GB.

A **token** is one piece of text. A common word may be one token. In this model each digit is its own token, so a long number is many tokens. "10k tokens" means about ten thousand pieces.

| What is in memory | Size |
|---|---|
| The model file (BF16, explained in the software section) | about 3.8 GB |
| Notes kept per token | about 112 KB each |
| A 16,384-token chat (course baseline) | about 1.75 GB of notes |
| An 8,192-token chat | about 0.9 GB of notes |
| A 16,384-token chat | about 1.75 GB of notes |
| A 32,768-token chat | about 3.5 GB of notes |

The 112 KB figure comes from the shape of this model: 28 layers, 8 note-heads, 128 numbers wide, two bytes each, and both a key and a value. 2 × 28 × 8 × 128 × 2 bytes = 114,688 bytes, which is 112 KiB.

The course PDF baseline is a **16,384-token** cache (fits beside the 3.8 GB file). **32,768** does not fit on 8 GB. `./scripts/start_server.sh` serves **`-c 16384`** to match that baseline.

```mermaid
flowchart LR
  subgraph board [8 GB on the Raspberry Pi 5]
    W[Model file 3.8 GB]
    K[Chat notes 112 KB per token]
    O[Linux and the server]
  end
  W --- K --- O
```

---

## Part 2. Software setup

The software is everything installed on that board so the model can answer, call a fake app, and write down watts and degrees.

### What gets installed

From a fresh Raspberry Pi OS, the build needs a compiler, CMake, git, and Python:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libcurl4-openssl-dev python3-venv python3-dev
```

Then the project itself:

```bash
git clone --recurse-submodules --shallow-submodules \
  git@github.com:WajahatRiaz/g7a1-ai-edge-devices-project.git
cd g7a1-ai-edge-devices-project
./setup.sh
```

`./setup.sh` does four jobs:

1. Downloads two third-party code trees if they are missing. **llama.cpp** is the program that runs the model on a normal processor, without a large NVIDIA GPU. The copy here is commit `d1eb0de`. **Gorilla** is the Berkeley tool-use exam; we use only its fake apps.
2. Creates `.venv`, a private Python library folder, and installs two small libraries: `requests` (to talk to the model server) and `PyYAML` (to read the settings file).
3. Builds four programs into `build/llama.cpp/bin/`: `llama-server` (answers chat requests), `llama-cli` (one question in the terminal), `llama-quantize` (makes a smaller copy of the model later), and `llama-imatrix` (records which weights matter, also later).
4. Cuts the made-up TradingBot padding in `long_context.py` if that cut is not already there. The same file is used by our runner and by the exam's checker.

A second Python folder, `.venv-convert`, is created only when the model is downloaded. It holds the heavier libraries (`torch`, `numpy`) that turn the published model into our file. The harness does not need them.

The model weights are not in git. They are downloaded from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and converted locally, or taken from the project GGUF repo [WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine):

```bash
./scripts/download_and_convert_baseline.sh
```

**Qwen3-1.7B** is the model, from Alibaba's Qwen team. "1.7B" means about 1.7 billion learned numbers. Those numbers are the **weights**. The converted file is `models/qwen3-1.7b-bf16.gguf`, about 3.8 GB.

**GGUF** is the file format llama.cpp reads. **BF16** is the 16-bit layout of the starting file (`models/qwen3-1.7b-bf16.gguf`, ~3.8 GB). **FP16** is another 16-bit layout this Pi can multiply faster (`models/qwen3-1.7b-f16.gguf`); it does **not** replace the BF16 baseline file. **Q8_0** is a quantized copy (`models/qwen3-1.7b-q8_0.gguf`, ~2.1 GB), built with `llama-quantize` via `./scripts/quantize_weights.sh Q8_0`. The official Hugging Face GGUF for this model is also Q8; our path is BF16 baseline → measured FP16 and Q8 experiments on the Pi.

### How a run is started

Two terminals. The first starts the server and is left alone:

```bash
./scripts/start_server.sh
```

That is this command:

```bash
llama-server \
  -m models/qwen3-1.7b-bf16.gguf \
  -c 16384 --jinja --webui \
  -t 2 -tb 4 -np 1 \
  --host 127.0.0.1 --port 8080
```

| Flag | Meaning |
|---|---|
| `-m` | Which model file |
| `-c 16384` | The longest chat the server holds — **16k**, the course A1 baseline |
| `--jinja` | Use Qwen's official chat template, including the scratchpad called thinking |
| `--webui` | Also serve a browser chat at `http://127.0.0.1:8080/` |
| `-t 2` | Two cores write new tokens |
| `-tb 4` | All four cores read the incoming chat |
| `-np 1` | Prepare memory for one chat. The default of four would reserve four copies of the chat notes and slow this model down |
| `--host 127.0.0.1` | This machine only. The model is not on the public internet |

`--flash-attn auto` is left unset, so the server uses its default. Flash attention is a faster way to do the step where each token looks at the others. The default turns it on when the model supports it.

The second terminal, once the server says it is listening, runs the measurement:

```bash
./scripts/run_baseline.sh
```

### The programs, one by one

| Program | What a person would use it for |
|---|---|
| `setup.sh` | Install libraries, build llama.cpp, and apply the TradingBot padding cut |
| `scripts/download_and_convert_baseline.sh` | Download Qwen3 and write the BF16 file |
| `scripts/ensure_convert_venv.sh` | Create the heavier Python folder used only for that conversion |
| `scripts/prepare_tasks.py` | Copy the exam questions into train, test, and extra files |
| `scripts/start_server.sh` | Start the model and leave it running |
| `scripts/chat_once.sh` | Ask one question in the terminal. This is not a multi-step tool chat |
| `scripts/run_harness.py` | Play a saved task: send the chat, run tools, write timings. `run_harness.sh` is the same thing |
| `scripts/run_baseline.sh` | One held-out harness task, then a reading-speed sweep, with power logging (`--config` selects the stack) |
| `scripts/week2_phase_a.sh` | Build FP16 and Q8 GGUF artifacts (Phase A) |
| `scripts/week2_b1_prompt_cache.sh` … `week2_b4_kv_q8_0.sh` | One Week 2 experiment each: restart server, wait for health, `run_baseline` |
| `configs/experiments/*.yaml` | Week 2 one-knob settings; `A1_CONFIG=… ./scripts/start_server.sh` |
| `scripts/characterize_baseline.py` | The sweep alone: dummy prompts of 512, 2,048, and 4,096 tokens |
| `scripts/sample_device.py` | Read watts, degrees, throttle, and server memory on `device.interval_s` (now 2 seconds). `sample_device.sh` wraps another command with that log |
| `scripts/export_dashboard.py` | Turn the logs into `docs/data/dashboard.json`. `export_dashboard.sh` is the same thing |
| `scripts/run_test_accuracy.sh` | Score all 12 exam tasks on the Pi (wraps the harness with device logging) |
| `src/a1_agent/client.py` | The code that sends a chat to llama-server |
| `src/a1_agent/schemas.py` | Loads the 30 tool descriptions |
| `src/a1_agent/backends.py` | Runs the fake trading account and inbox |
| `src/a1_agent/parse.py` | Checks that a tool request names a real tool and fills in the required arguments |
| `src/a1_agent/harness.py` | The loop: chat, tool, chat again, and the per-turn timings |
| `configs/baseline.yaml` | The starting settings, so a later experiment changes a file instead of a habit |
| `docs/index.html` | The public page of past runs, from GitHub Pages |

```mermaid
flowchart LR
  subgraph files [Files in the project]
    Y[baseline.yaml settings]
    T[Saved exam questions]
    H2[Our harness]
  end
  subgraph built [Programs built on the Pi]
    L[llama-server runs the model]
    Q[llama-quantize makes smaller copies later]
    I[llama-imatrix measures which weights matter later]
  end
  Y --> L
  T --> H2
  H2 --> L
```

`llama-quantize` and `llama-imatrix` are already compiled. The starting measurement uses the full BF16 file only.

---

## Part 3. The project

### The project in one page

A **language model** is a program that continues text. You give it a conversation. It predicts the next piece of text, then the next, until it stops.

An **agent** is that model plus a rule: when the text is a request to use a program, actually run the program, paste the result back into the conversation, and let the model continue. The programs are called **tools**. In this project the tools are a pretend stock-trading account and a pretend inbox.

The whole agent has to run on one small computer, a **Raspberry Pi 5** with 8 GB of memory. Nothing is sent to a bigger computer to do the thinking. The course forbids that.

The hard part is length. Every tool reply is pasted onto the conversation. The next question sends the entire conversation again. A short chat becomes a very long document, and the small computer has to read all of it, every time, and still produce a correct tool request at the end.

```mermaid
flowchart LR
  Q[A person asks something] --> M[The model reads the whole chat]
  M --> T[The model asks a tool to do something]
  T --> R[The tool replies with text]
  R --> M
  M --> A[The model answers, or asks another tool]
```

Two jobs are measured separately:

- **Speed, memory, heat, power, and accuracy** are measured on this Pi. The full held-out **12** exam tasks on BF16 took many days of wall time; we treat that score as a **floor**, not a shipping target.

---

## Story for the final talk (20 Dec 2026)

### Pitch (30 seconds)

We run **Qwen3-1.7B** as a **tool-calling agent** entirely on an **8 GB Raspberry Pi 5**. Long chats force the model to **re-read the whole conversation** every turn unless we cache prompts and shrink weights. We measured **one knob at a time**, scored the **12 held-out BFCL exam tasks**, and **discarded** stacks that were fast but wrong or slow without caching. **Ship:** **Q8 weights + prompt cache**. **Demo:** a fresh viva task (`demo_viva_goog_watch`) plus the **Web UI** on that stack. BFCL on the plain BF16 baseline **fails most sessions (3/12)** — that is expected; the point is **not to regress** when we turn optimizations on.

### What we tried (chronology)

| Period | What | Outcome |
|--------|------|---------|
| Nov 2026 | BF16, stateless, 16k context — one exam task + sweep | **Baseline** — ~12.6 h on task 118; ~1.45 / ~0.50 tok/s @ 4096 |
| 30 Nov – 2 Dec | Prompt cache → FP16 → Q8 → KV q8₀ → **Q8+cache** | See [lineage](#lineage-kept-vs-discarded); combined stack wins on wall time |
| Dec 2026 | Q4_K_M ± imatrix, KV+cache, thinking-off | **Discard** on accuracy (0–40% on task 118) despite speed |
| 18–19 Dec | `long_extra` @ 32k **full** dumps; **filter** policy | **Full** fails (>32k tokens); **filter** worked once then **code reverted** — policy lives in report/Task 7 |
| 18–19 Dec | **5d** BF16+KV on early-detail; **5f/5g** mixed KV on BF16 | **Cancelled** — same ~12 h pathology as KV-only; rationale in [§5d](#task-5d--kv-on-early-detail-handout) / [§5f/5g](#tasks-5f--5g--mixed-kv-k-q8--v-q4--cancelled) |
| Dec 2026 | **5b** imatrix + Q4 measured on Pi | **40%** vs **0%** generic Q4 on 118 — still **discard** |
| 19 Dec | **Task 8** — `start_final_stack.sh`, demo harness, cold/warm | **Done** — rehearsed demo path |
| Dec 2026 | **3f** full 12-test on BF16 baseline | **3/12** sessions, **29/50** turns — **accuracy floor** before optimization |

### Why we discarded options (rules we used)

1. **Faster is not enough.** Q4 and aggressive KV paths were fastest or smallest RSS but **broke BFCL** (0–40% on held-out turns). They never became candidates for the final stack.
2. **KV quantization alone loses on stateless multi-turn.** KV shrinks cache bytes and helps **decode** on sweeps, but with `cache_prompt: false` every turn still **re-prefills on BF16 weights** — session wall stayed ~12 h. **Discard** KV-only; do not rerun BF16+KV for days ([5d](#task-5d--kv-on-early-detail-handout), [5f/5g](#tasks-5f--5g--mixed-kv-k-q8--v-q4--cancelled)).
3. **Thinking off broke funding.** Without thinking scratchpad, the model promised to fund an account and **never called** `fund_account`. **Discard** thinking-off at primary stack.
4. **32k context + full tool dumps overflow 8 GB.** `long_extra` with **full** long-context payloads exceeded the server slot (~34.5k tokens requested). **Discard** that policy for this board; **filter** (truncate tool output) was validated once — details for the **report** ([long-extra note](#long-extra-context-overflow-18-dec-2026--report-failure--filter-rerun)).
5. **Ship only if accuracy ≥ BF16 floor on the same 12 tasks.** North-star table: [handout metrics](#handout-metrics-and-stack-comparison-checklist-evidence). BF16 **3/12** is the bar; Q8+cache **x/12** is the pending proof.

### What we keep (final serving stack)

| Item | Choice |
|------|--------|
| Weights | **Q8_0** GGUF (`configs/experiments/q8_prompt_cache.yaml`) |
| Client | **`cache_prompt: true`**, append-only harness history |
| Context | **16k** (`-c 16384`) — PDF baseline that fits beside ~2 GB weights |
| Threads / pin | **4** threads, **`taskset 0–3`** ([§4a/4c](#task-4a-and-4c--runtime-serving-handout)) |
| Thinking | **On** (Qwen thinking-mode sampling) |
| Accuracy gate | No regression vs BF16 **3/12** · **29/50** on full 12-test |

**Start for demo:**

```bash
./scripts/demo.sh --leave-server        # viva: clean prior demo runs → server → harness + metrics → export
./scripts/start_final_stack.sh          # 8a — Web UI @ http://127.0.0.1:8080/ only
```

Cold boot ~**34 s**; warm prefill ~**107×** faster than cold @ ~2048 tok ([§8a–8c](#tasks-8a--8b--8c--integration-final-stack)).

### Final demo (viva / 20 Dec)

**Show in the room (not in the slide deck numbers dump):**

1. **Stack** — `start_final_stack.sh` (Q8 + cache, pinned server).
2. **Live harness** — `demo_viva_goog_watch`: add **GOOG** to watchlist (task **not** in the 12 exam tasks); expect **valid tool calls** and recall check **PASS** (rehearsed **19 Dec**).
3. **One dashboard chart** — session wall: BF16 **12.6 h** → Q8+cache **~31 min** on the same held-out task 118.
4. **Accuracy story** — BF16 **3/12** is the **expected weak floor**; optimizations must meet or beat it (Q8+cache 12-test pending).

**Do not demo:** Q4 stack, BF16+KV overnight runs, or 32k full-dump `long_extra` (known failures).

### Presentation vs written report (24 Dec)

| In **this talk / viva** | In the **report only** (cite this doc + dashboard) |
|-------------------------|---------------------------------------------------|
| Problem, Pi constraints, lineage diagram, primary stack | Full **3b/3c** bandwidth and memory derivations |
| BF16 **3/12** floor + “no regression” rule | Per-stack **12-test** tables, per-task failure analysis |
| Demo script + cold/warm headline numbers | **5e** quant quality, **O1** Pareto plots, `decisions.csv` |
| Kept vs discarded **names** and one reason each | **Task 6** compression experiment (if run): method, hyperparameters |
| Dashboard link for sweeps | **Task 7** context policy (`filter` vs `full`), optional budget sweep |
| Checklist status snapshot | **3e** single-turn vs session (if not run: explicit deferral) |
| Reproducibility pins (SHA, GGUF hashes) | Appendix: full harness logs, export commands, rejected runs |

Optional Pi work before **24 Dec** (report text can mention as “scheduled” or “out of scope”): **Q8+cache 12-test**, **Task 6** compression, **Task 7** context policy hardening.

---

### Words for the experiment

Parts 1 and 2 already define the board, tokens, the model file, and the programs. These are the words the experiment adds.

**Prompt.** The text we send in: the standing instructions plus the whole conversation so far.

**Prefill.** The model reading that prompt. On a long chat this is most of the wait.

**Decode.** The model writing new tokens, one by one, including its scratchpad and the tool request. Speed is quoted in tokens per second.

**Tool, schema, tool call.** A tool is a function the model may ask to run, such as "add MSFT to the watchlist." A schema is the written description of that function. A tool call is the model naming one and filling in the arguments. The harness checks the name and the required arguments, then runs it.

**BFCL.** The Berkeley Function Calling Leaderboard, a public exam for "can a model use tools?" It ships fake apps with real code, so a call can be executed and the resulting account can be checked. We use that code. We do not submit scores to their website.

**TradingBot and MessageAPI.** Two of those fake apps. TradingBot is a stock account with 20 actions. MessageAPI is an inbox with 10. The course requires TradingBot. MessageAPI brings the set to 30, the top of the allowed range.

**Turn.** One user message, plus everything the model and the tools do before the next user message.

**Session.** The whole task, several turns long.

**Prefix cache off.** A prefix is the start of the prompt that is identical to last time. The server will reuse that reading unless we say no. The starting experiment says no (`cache_prompt: false`). Every turn, the full conversation is sent and read again. That is the "before" picture. Turning the cache on is a later experiment.

**Thinking mode.** Qwen3 can write a private scratchpad before it answers. With thinking off, the model said it would add money to an account and then stopped without calling `fund_account`. With thinking on, it called `fund_account(amount=2203.4)`. The starting setup leaves thinking on. That is also Qwen's default.

**Sampling.** When several next tokens are plausible, sampling picks one. Temperature 0.6, top-p 0.95, and top-k 20 are Qwen's recommendation for thinking mode. Temperature 0 would always pick the single most likely token. The course note asked us not to use that here. If thinking is compared later with thinking off, that recipe is temperature 0.7, top-p 0.8, top-k 20.

**System prompt.** The standing instructions at the top of every chat, including the 30 tool descriptions.

**Train split and test split.** 26 tasks we may later learn from, and 12 exam tasks we score and do not tune on. The exam tasks are held out.

**Early detail.** A fact near the start of a long chat that a later question asks for. Two exam tasks are built this way.

**Baseline.** The starting configuration, before any speedup. Later experiments change one setting and say whether the change was kept.

---

### What the course asks for, in order

The handout wants a before-and-after story. First measure the plain setup. Then change one thing, measure again on the same exam, and keep the change only if it helps.

| When | Due | What "done" means, in plain words |
|---|---|---|
| Week 1 | 29 Nov 2026 | The tools, the questions, the harness, and a measured starting run on the Pi |
| Week 2 | 6 Dec 2026 | Reuse work the model already did, and try smaller copies of the weights — **measured on the Pi (Nov 30 – Dec 2026)** |
| Final talk and demo | 20 Dec 2026 | One more way to shrink the model, one way to handle long chats, and a live demo |
| Written report | 24 Dec 2026 | The code and a report that matches the numbers |

What Week 1 includes:

- **The questions.** 20 to 30 tools, TradingBot included, chats that get long, at least five tasks meant to reach 16k–32k tokens, at least two where the answer depends on something said early, and an exam set we do not tune on.
- **The harness.** For every turn, write down how many tokens were sent, how many were read again, how long reading took, how long writing took, how long the tool took, and whether the tool call was well formed.
- **The characterization.** Time reading and writing at three or more lengths. Say how much memory was used. Check whether writing speed is limited by memory bandwidth. Report the clock time of a turn and of a whole session.

What every later change must still report: did the session succeed, were the calls valid, the time split into reading / writing / tool, how long until the first call on a cold start and on a warm start, peak memory, energy for the session, and whether the chip got hot enough to slow down.

---

### How one question moves through the system

```mermaid
flowchart TB
  subgraph pi [On the Raspberry Pi]
    U[A saved user message] --> H[Our harness]
    H -->|sends the entire chat, and says do not reuse last time| S[llama-server]
    S --> M[Qwen3 reads it and writes]
    M --> C{Did it ask for a tool?}
    C -->|yes| B[TradingBot or the inbox runs]
    B --> H
    C -->|no| E[This turn is over]
    V[Device sample: watts, degrees, memory] --> J[A log line]
    H --> J
    H --> T[Full test split optional]
    T --> J
  end
  J --> D[A JSON file for the website]
  D --> P[The public dashboard]
```

Step by step:

1. The harness builds the message. At the top are the standing instructions and all 30 tool descriptions. Under that is every earlier user message, model reply, and tool result.
2. It sends that to llama-server with `cache_prompt: false`, so the server reads it from the first token.
3. The model first writes its thinking, then either a tool call or a normal reply. It may write up to 2,048 new tokens (`max_tokens`). An earlier cap of 512 was small enough that thinking could use the whole budget and the tool call never appeared.
4. If there is a tool call, the harness checks the name and the required arguments, runs the fake app, and appends the app's reply.
5. The next request includes that reply. The old text is sent again.

For all 12 exam tasks on the Pi, use `./scripts/run_test_accuracy.sh` (long). The default baseline uses one held-out task plus the characterization sweep.

---

### The questions and the two fake apps

The list of tools is `configs/tool_subset.json`.

| Fake app | How many actions | What a person would recognize |
|---|---|---|
| TradingBot | 20 | Look up a stock, see the balance, place or cancel an order, edit a watchlist, read past deposits and withdrawals |
| MessageAPI | 10 | List messages, send one, delete one, similar inbox actions |

The questions come from BFCL's long-chat set, file `BFCL_v4_multi_turn_long_context.json`. A question is kept only when every app it needs is one of those two, and it does use TradingBot. `scripts/prepare_tasks.py` copies them into three files.

| Pile | How many | File | What it is for |
|---|---|---|---|
| Questions kept from BFCL | 33 | | The raw pool |
| Practice | 26 | `data/tasks/train.jsonl` | May be used later to build a smaller model. Not the reported exam |
| Exam | 12 | `data/tasks/test.jsonl` | Scored, and not used to tune |
| Extra long tasks we wrote | 5 | `data/tasks/long_extra.jsonl` | Meant to push length. Two of them are inside the exam because they hide an early fact |

The default timed run on the Pi uses one **held-out test** task (`multi_turn_long_context_118` in `configs/baseline.yaml`), matching the PDF requirement to run the harness on the test split before optimization. The five tasks in `long_extra.jsonl` remain for later 16k–32k experiments; `long_extra_03_fund_after_dump` previously made the Pi read about 36,000 tokens (~7 h at ~1.4 tok/s). Treat workloads well above ~10,000 tokens as out of scope for the BF16 baseline until FP16 or prompt caching land.

#### Why some tool replies are enormous

Long-context mode in TradingBot pads some replies with made-up extra records. The real answer is at the front. The padding is not saved into the account. It exists so the chat gets long.

Because this model spends a whole token on each digit, a page of fake prices and timestamps becomes a huge prompt. A course note measured the uncapped tools:

| Reply | Before we cut the padding | After the cut |
|---|---|---|
| One stock quote, `get_stock_info` | about 31,600 tokens | about 7,900 tokens |
| Transaction history | about 49,300 tokens | about 4,900 tokens |
| A typical TradingBot chat, counting tool text only | middle of the pack 32,000–36,000 tokens, longest about 67,000 | middle 8,000–11,000, longest about 18,000 |

The other fake apps in that note stayed near 3,000 tokens. The "~11,000 tokens" in the course handout matches the cut version, not the raw padding.

`setup.sh` adds four lines to the end of `long_context.py` if they are not already there:

```python
MA_5_EXTENSION = MA_5_EXTENSION[:500]
MA_20_EXTENSION = MA_20_EXTENSION[:500]
WATCH_LIST_EXTENSION = WATCH_LIST_EXTENSION[:500]
TRANSACTION_HISTORY_EXTENSION = TRANSACTION_HISTORY_EXTENSION[:100]
```

In ordinary language: keep the first 500 padded moving-average points, the first 500 padded watchlist entries, and the first 100 padded transactions. Drop the rest.

That file is the one both sides import. The harness runs the tools from it. BFCL's checker, the program that decides whether the final account looks right, imports the same file on this machine. If only one copy were cut, a run could do the right thing and still be marked wrong, because the checker would be simulating a different, longer tool. There is no second copy under the Python environment. Both `import bfcl_eval` and the harness point at `third_party/gorilla/.../long_context.py`.

The course note replayed the official answers for all 50 TradingBot long-context tasks with and without the cut. The final accounts matched, and no official call started failing. Our own check: after the cut, `get_stock_info("AAPL")` returned 7,983 characters of compact JSON, in the same range as "about 7,900 tokens" once digits are split apart.

The timed watchlist task is started without the long-padding switch. The cut still matters as soon as we turn that switch on.

---

### The starting settings, one by one

These live in `configs/baseline.yaml`. Later experiments change one row and say whether the change was kept.

| Setting | Value | What it means if you have not seen it |
|---|---|---|
| Weights | the BF16 GGUF | The full starting file. A faster 16-bit layout is the first experiment, and it does not replace this file |
| Context | 16,384 tokens | Course baseline cache; how long one chat may grow on the server |
| Reuse earlier reading | off | Every turn is read from the first word again |
| Tool descriptions | all 30, in the instructions, and also sent as a tool list | The model can see them, and the server can return a structured call |
| Thinking | on | The model may write scratch work before the call. Turning it off made it skip a required call |
| How the next word is chosen | temperature 0.6, top-p 0.95, top-k 20 | Qwen's published recipe for thinking mode. The non-thinking recipe, if we compare later, is 0.7, 0.8, and 20 |
| Longest reply | 2,048 new tokens | Enough room for scratch work and the call |
| Forced output format | off | We do not make the server reject text that fails a grammar. The baseline is "let the model speak" |
| Cores | 2 for writing, 4 for reading, 1 chat slot | Matches the 4-core board without reserving four copies of the cache |

```mermaid
sequenceDiagram
  participant H as Harness
  participant S as llama-server
  participant B as TradingBot
  H->>S: Entire chat so far, please read it all
  S-->>H: Scratch work, then a tool request
  H->>B: Run it, if the request is well formed
  B-->>H: Text result
  H->>S: The same chat again, with that result stuck on the end
```

The Pi script that measures this starting point is `./scripts/run_baseline.sh` (steps are listed under `pi_scenarios` in `configs/baseline.yaml` and can be run separately with `--only session`, `--only characterize`, or `--only export`). By default it does two things:

1. One held-out harness task (`session`: test split, device trace).
2. A speed sweep (Task 3): dummy prompts of 512, 2,048, and 4,096 tokens with 32-token decode, separating reading from real tool chat.

A wrapper, `./scripts/sample_device.sh`, starts the power and temperature log before each of those and stops it when the command exits. `./scripts/export_dashboard.sh` copies the summary into the file the website reads.

---

### What gets written down

| What | Everyday meaning | Where it comes from |
|---|---|---|
| Prompt tokens | How long the chat was when we sent it | The server's own timing line |
| Cached tokens | How much of that the server skipped because it matched last time | Same line. In the baseline this should stay at zero, because we asked it not to skip |
| Generated tokens | How much the model wrote, including thinking | Same line |
| Prefill time | How long the reading took | Harness, per turn |
| Decode time | How long the writing took | Harness, per turn |
| Tool time | How long the fake app took. These apps are instant compared with the model | Harness |
| Wall time | Reading plus writing plus the tool, as a clock would see it | Harness |
| Call validity | The function exists, and the required arguments were filled in | Our checker |
| Session success | The account ended in the state the task asked for. Examples: the balance equals a number, the watchlist contains a symbol, an early fact was recalled | Per-task checks |
| Power | Watts, from voltage times current on each supply rail that reports both | The archived runs sampled every 600 seconds. Sparse samples limit the precision of energy estimates. |
| Temperature | Degrees Celsius of the main chip | `measure_temp` |
| Throttle | Whether the chip has cut its speed | `get_throttled` |
| Peak memory | The most RAM the server process itself used | High-water mark of that process, not "how full is the 8 GB" |
| Bandwidth check | A back-of-the-envelope: if each new token must reread the whole weight file, does the measured writing speed match the board's memory speed? | See **Task 3 summary** under the Nov 2026 baseline runs (~0.5 decode tok/s on sweep) |

Rails named `EXT5V` and `BATT` report a voltage and no current. They are left out of the watt sum. Inventing an input power from voltage alone would be a guess.

The throttle word is a bit field. The low half says what is true right now: undervoltage, frequency capped, throttled, soft temperature limit. The high half says what has happened at any time since boot. `0x80000` means "the soft temperature limit happened earlier." By itself that does not throw the run away. During the 26 Nov run the value was `0xe0006`, which means the frequency is capped and the CPU is throttled right now, and those events are also in the since-boot history.

The website keeps one card per run, named by date and time. The next run of the same kind is drawn against the previous one. A shorter reading time is better. A higher tokens-per-second number is better.

---

### Finished baseline runs (Nov 2026)

Two dated archives are on the dashboard. Paths live under `results/baseline/history/` on the Pi (not in git).

#### Held-out harness — `2026-11-27T09-37-23Z`

`./scripts/run_baseline.sh` with the default session: one **test** task, `multi_turn_long_context_118`, device logging on.

| What we measured | Value | How to read it |
|---|---|---|
| Tool call validity | **5/5** | The original validator checked tool names and required keys. This archive has exit code 1, unknown session success and an unverified decode thread count, possibly two. |
| Last-turn prompt size | **6,414 tokens** | Stateless: the full chat is resent each turn |
| Reading speed (typical) | **~1.4 tokens per second** on long prefills | Matches the course expectation for BF16 on this Pi |
| Writing speed (typical) | **~0.45 tokens per second** on decode | Slower than prefill; fits a bandwidth-heavy decode story |
| Wall time | **~12.5 hours** for the whole task | Multi-turn, full reread each step |
| Peak server RSS | **5.69 GiB** | High-water mark of the server process |
| Energy | **~311 kJ** | Integrated rail power over the run |
| Peak temperature | **74.7 °C** | `throttled_during` empty on this run (unlike the hot 26 Nov snapshot) |

#### Characterization sweep — `2026-11-29T05-25-53Z`

Prefill/decode at target lengths **512, 2048, 4096** (`cache_prompt: false`).

| Target length | Prefill tok/s | Decode tok/s |
|---|---|---|
| ~512 | 1.45 | 0.58 |
| ~2048 | 1.45 | 0.54 |
| ~4096 | 1.45 | 0.50 |

| Device (sweep) | Value |
|---|---|
| Wall time | ~70 minutes for all three lengths |
| Peak RSS | 6.13 GiB |
| Energy | ~28 kJ |
| Peak temperature | 73.6 °C, no throttle flagged |

#### Task 3b — memory breakdown (handout)

**Weights (mmap’d GGUF)** — file size vs peak server RSS on held-out task 118:

| Format | File | Roofline (GiB) | Peak RSS (indicative) |
|--------|------|----------------:|----------------------:|
| BF16 baseline | `models/qwen3-1.7b-bf16.gguf` | 3.8 | ~5.7–6.1 |
| FP16 | `models/qwen3-1.7b-f16.gguf` | 3.8 | ~5.3 |
| Q8_0 | `models/qwen3-1.7b-q8_0.gguf` | 2.1 | ~5.2 stateless · ~4.9 with prompt cache |
| Q4_K_M | `models/qwen3-1.7b-q4_k_m.gguf` | 1.1 | ~3.8 |

RSS includes KV, allocator, and chat state — not equal to GGUF size alone.

**KV cache:** Qwen3-1.7B → **114,688 bytes/token** (~112 KiB) in dashboard roofline (28 layers × 8 heads × 128 dim × key+value × 2 bytes). At **16,384** tokens ≈ **1.75 GiB** notes beside **3.8 GiB** weights (Part 1 table). **KV q8₀** lowers RSS (~**4.8 GiB** peak vs ~**6.1 GiB** on task 118, BF16 weights, stateless client).

#### Task 3c — bandwidth and decode (handout)

**Sweep @ ~4096 tokens:**

| Stack | Prefill tok/s | Decode tok/s | Peak RSS (GiB) |
|-------|--------------:|-------------:|---------------:|
| BF16 stateless | 1.45 | 0.50 | ~6.1 |
| KV q8₀ (BF16 weights) | 1.37 | 0.99 | ~4.8 |
| Q8 stateless | 32.3 | 2.55 | ~5.2 |
| **Q8 + prompt cache** | 27.3 | 2.43 | ~4.9 |

**Back-of-envelope:** at BF16 decode ~0.50 tok/s, touching ~3.8 GiB weights ≈ **1.9 GiB/s** — below Pi DRAM pin bandwidth (~15–20 GB/s shared). Decode is **memory-limited in the roofline model** but **CPU/kernel bound** in practice on four A76 cores. **Q8** and **prompt cache** are the practical levers; KV q8₀ alone does not fix stateless session wall time.

Evidence: `results/baseline/history/*/characterization.json`, [dashboard](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/).

#### Task 3 summary (bandwidth and memory, for the handout)

- The 16k KV cache uses about **112 KiB per token**. Peak server RSS reached 5.69 GiB in the held-out session and 6.13 GiB in the sweep.
- **Thermal:** Both finished runs stayed below aggressive throttling; the dashboard lists max temp and energy.
- **Bandwidth-bound decode (back-of-envelope):** Each decoded token must touch essentially the full **~3.8 GiB** BF16 weight tensor plus growing KV state. With decode ≈ **0.50 tok/s** at 4096 context, that is ≈ **1.9 GiB/s** of weights+KV traffic per second if we assume one full weight pass per token — well below the Pi 5’s theoretical DRAM bandwidth (order of **~15–20 GB/s** shared), so the bottleneck is not “the wire is saturated” but **CPU memory access and kernel efficiency** on a small core count (and long BF16 paths). Prefill at **~1.45 tok/s** is higher because batched prompt processing amortizes memory traffic differently than single-token decode. After Week 2, **Q8** sweeps reach **~2.5 decode tok/s** and **~32 prefill tok/s** at 4096 — consistent with smaller weights and faster FP paths, not a change to DRAM hardware.

#### Historical note: 26 Nov 2026

An earlier in-progress harness saw **~0.53 prefill tok/s** at **93–95 °C** with active throttling—useful as a cautionary snapshot, **not** the baseline we report now.

An abandoned long funding task once moved about **36k tokens** at ~1.4 tok/s (~7 h). That scale is what FP16 and prompt caching are meant to make practical; it is out of scope for the timed BF16 baseline on one evening.

---

### Finished Week 2 runs (30 Nov – 2 Dec 2026)

Week 2 followed the handout: **one knob at a time**, same exam task (`multi_turn_long_context_118`, test split, `limit: 1`), same 16k context and thinking-on chat template. Configs live in `configs/experiments/`; measurements use `./scripts/run_baseline.sh --config …` after `./scripts/start_server.sh` with matching `A1_CONFIG`.

#### Summary table

| Experiment | Config | Held-out archive | Wall time | Call validity | Sweep archive | Verdict |
|---|---|---|---:|---|---|---|
| **Baseline** (reference) | `configs/baseline.yaml` | `2026-11-27T09-37-23Z` | **12.6 h** | 5/5 | `2026-11-29T05-25-53Z` | Starting point |
| **Prompt cache** | `prompt_cache.yaml` | `2026-11-30T11-25-16Z` | **2.0 h** | 6/6 | `2026-11-30T13-23-44Z` | **Keep** |
| **FP16 weights** | `fp16_weights.yaml` | `2026-12-01T05-44-58Z` | **1.4 h** | 6/6 | `2026-12-01T07-07-46Z` | **Keep** |
| **Q8 weights** | `weight_q8_0.yaml` | `2026-12-01T13-57-18Z` | **1.0 h** | 6/6 | `2026-12-01T14-59-32Z` | **Keep** |
| **KV cache q8_0** (BF16 weights) | `kv_q8_0.yaml` | `2026-12-01T19-15-19Z` | **12.7 h** | 4/4 | `2026-12-02T07-54-34Z` | **Discard** (for stateless multi-turn) |
| **Q8 + prompt cache** (combined) | `q8_prompt_cache.yaml` | `2026-12-02T12-07-02Z` | **~31 min** | 5/5 | `2026-12-02T12-37-57Z` | **Keep — primary serving candidate** |

**How to read call validity:** schema and required arguments for each tool call the model emitted. **Session success** (`success` in BFCL) is often `null` on long-context tasks here; we still report validity counts. The KV held-out run completed **4/4** valid calls in **9 turns** (fewer turns than other stacks); treat it as weak evidence until a full functional check.

**Median turn timings (held-out harness, indicative):**

| Stack | Median prefill (ms) | Median decode (ms) |
|---|---:|---:|
| Baseline BF16 stateless | ~4,112,000 | ~318,000 |
| Prompt cache + BF16 | ~59,000 | ~239,000 |
| FP16 stateless | ~234,000 | ~107,000 |
| Q8 stateless | ~218,000 | ~108,000 |
| KV q8_0 + BF16 stateless | ~4,527,000 | ~163,000 |
| **Q8 + prompt cache** | (see dashboard held-out run) | (see dashboard) |

Prompt caching removes almost all of the multi-turn **prefill** cost on later turns. FP16 and Q8 shrink both prefill and decode while keeping the stateless client. **Combining Q8 with prompt cache** cuts the same held-out session from **12.6 h** (baseline) to **~31 min** with **5/5** call validity — the strongest Week 2 result.

#### Characterization sweeps (512 / 2048 / 4096, tok/s)

Decode at 4096 tokens:

| Stack | Prefill tok/s (≈4096) | Decode tok/s (≈4096) |
|---|---:|---:|
| Baseline BF16 | 1.45 | 0.50 |
| Prompt cache | 1.44 | 0.91 |
| FP16 | 28.43 | 1.84 |
| Q8 | 32.25 | 2.55 |
| KV q8_0 (weights still BF16) | 1.37 | 0.99 |
| **Q8 + prompt cache** | **~27.3** | **~2.4** |

KV quantization **helps decode on dummy sweeps** but does **not** shorten the stateless harness session, because each turn still resends the full chat and the client keeps `cache_prompt: false`. The **combined Q8 + cache** stack still wins on **session wall time** (~31 min held-out); the sweep is a short synthetic load, not the multi-turn harness.

#### Device notes (held-out)

| Stack | Peak server RSS | Energy | Peak temp | Throttle |
|---|---:|---:|---:|---|
| Baseline | 5.69 GiB | ~311 kJ | 74.7 °C | none |
| Prompt cache | 5.66 GiB | ~44 kJ | 73.6 °C | none |
| FP16 | 5.27 GiB | ~37 kJ | 83.4 °C | soft temp limit once |
| Q8 | 5.19 GiB | ~30 kJ | 76.8 °C | none |
| KV q8_0 | 4.83 GiB | ~313 kJ | 74.1 °C | none |
| **Q8 + prompt cache** | **4.95 GiB** | **~11 kJ** | 67.5 °C | none |

#### Key findings (for the 6 Dec talk)

1. **Biggest win:** `cache_prompt: true` on BF16 (**12.6 h → 2.0 h** on the held-out task).
2. **Weight format:** FP16 and Q8 further cut session time to **~1.4 h** and **~1.0 h** (stateless).
3. **Best measured stack:** **Q8 + prompt cache** — **~31 min**, **5/5** validity, **~11 kJ** vs **~311 kJ** on baseline held-out.
4. **KV q8_0 alone:** Lower RSS and better sweep decode, but **no** session-time win with a stateless client; **discard** as a lone knob (retest with cache is still on the pending runbook).
5. **Accuracy:** BF16 **12-test floor** — **3/12** sessions, **29/50** turns (**58%**); weak baseline is **expected**. **Q8+cache** 12-test pending for the no-regression gate.

#### Lineage (kept vs discarded)

```mermaid
flowchart TD
  B[Baseline BF16 stateless<br/>12.6 h session]
  B --> P[Prompt cache<br/>2.0 h — KEEP]
  B --> F[FP16 weights<br/>1.4 h — KEEP]
  B --> Q[Q8 weights<br/>1.0 h — KEEP]
  B --> K[KV q8_0 only<br/>12.7 h — DISCARD alone]
  Q --> QC[Q8 + prompt cache<br/>~31 min — KEEP primary]
  P --> QC
```

**Recommended serving stack:** **`configs/experiments/q8_prompt_cache.yaml`** (measured `2026-12-02T12-07-02Z` / `12-37-57Z`). BF16 **12-test** scored (**3/12**, **29/50**); next Pi queue: same exam on **Q8+cache**.

#### Task 4a and 4c — runtime serving (handout)

Stack for these checks: **`configs/experiments/q8_prompt_cache.yaml`** (Q8 weights, `cache_prompt: true`). Checklist: **Done** for both.

**4a — threads and CPU pinning**

- **Threads:** server `-t 4`, `-tb 4` from YAML (`read_server_config.py` → `A1_THREADS=4`).
- **Pin cores:** set `TASKSET_CPUS=0-3` when starting the server; `scripts/start_server.sh` wraps `llama-server` with `taskset`. Measured affinity mask **`f`**, `Cpus_allowed_list: 0-3`.
- **Artifacts:** `./scripts/run_task4a_4c.sh` writes `results/baseline/task4_checks/<timestamp>/4a_topology.txt` and `4a_characterize.log` (characterize at 512 / 2048 with cache on). Device archive example: `results/baseline/history/2026-12-18T20-55-21Z/characterization.json`.

**4c — template stability and prompt cache**

- **Append-only history:** the harness only appends user, assistant, and tool messages each turn (`src/a1_agent/harness.py`); it does not rewrite earlier turns.
- **Runtime cache:** probes on the Q8+cache stack show prefix reuse — e.g. **`cache_n: 35`**, **`prompt_n: 16`** on an extended turn (`4c_template_cache.json` in the same `task4_checks` folder).
- **Template:** `/apply-template` byte-prefix match holds through early user → assistant steps on the probe dialog; adding **tool** content extends the rendered string (expected). Production multi-turn runs use the harness message list with `cache_prompt: true`, consistent with dashboard archives for `q8_prompt_cache`.

**Reproduce**

```bash
tmux new-session -d -s task4 \
  'TASKSET_CPUS=0-3 A1_CONFIG=configs/experiments/q8_prompt_cache.yaml ./scripts/start_server.sh'
./scripts/run_task4a_4c.sh
```

For the written report, cite 4a pinning and thread count, plus 4c `cache_n` / `prompt_n` and append-only history.

#### Long-extra context overflow (18 Dec 2026) — report failure + filter rerun

| Run | Policy | Outcome |
|-----|--------|---------|
| `2026-12-18T09-17-59.443145Z` | `full`, `-c 32768` | **Failed** at turn 1: `llama-server` rejected **~34.5k** tokens (> 32 768). **5/5** valid calls on completed requests; `final_prompt_tokens` ≈ **30 484**. Peak RSS ≈ **7.3 GiB** — enlarging context on 8 GB is risky. |
| `long_extra_q8_cache_filter` | `filter`, `output_budget=8000` | **Measured once** — PASS, ~6.4k prompt tokens; filter **code later reverted** (dashboard archive remains). |

**Lineage:** `full` long dumps at 32k → **discarded**. **Filter** validated for Task 7 narrative in the **report**; not in the default harness today. See `docs/data/decisions.csv`.

#### Q4 / imatrix (measured 19 Dec 2026)

**5b** closed on the Pi: generic **Q4_K_M** **0%** vs **imatrix Q4** **40%** on task 118 — still **discard** both ([metrics table](#handout-metrics-and-stack-comparison-checklist-evidence)). GGUFs in `models/`; dashboard `2026-12-19T06-51-40Z`.

#### Versus the Week 2 handout (20 Dec snapshot)

| Handout ask | Status |
|---|---|
| Reuse prior reading (prompt cache) | **Done** — large session-time win |
| **4a** / **4c** | **Done** — [§4a/4c](#task-4a-and-4c--runtime-serving-handout) |
| Smaller / faster weight copies | **Done** — FP16, Q8; Q4 measured and **discarded** |
| KV-cache quantization | **Done** — **5c**; reject stateless BF16+KV paths |
| **5b** imatrix | **Done** — measure only; **discard** |
| Same exam, one knob, report metrics | **Done** — dashboard + archives |
| Combined **Q8 + prompt cache** | **Done** — primary stack |
| Full **12-task** accuracy | **Partial** — BF16 **3/12** · **29/50**; Q8+cache **pending** |
| Thinking off at best stack | **Measured** — **discard** (accuracy) |
| KV q8 **with** prompt cache | **Measured** — **discard** (accuracy) |
| **long_extra** band | **Partial** — one PASS on Q8+cache; 32k **full** failed |
| **8** integration + demo | **Done** — [§8](#tasks-8a--8b--8c--integration-final-stack) |

**Optional / report:** Task **6** compression, Task **7** context policy hardening — [PENDING_RUNBOOK](../configs/experiments/PENDING_RUNBOOK.md).

---

### A way to give the talk (20 Dec)

Follow [Story for the final talk](#story-for-the-final-talk-20-dec-2026) for the arc; use this order for slides:

1. **Part 1** — Pi 5, 8 GB, KV growth, 16k fits / 32k does not.
2. **Part 2** — Server + harness in two terminals (`start_final_stack.sh` for demo).
3. **Problem** — Stateless baseline re-reads the whole chat; task 118 **~12.6 h**.
4. **Method** — One knob, same 12 exam tasks, keep if accuracy and wall time justify.
5. **Lineage** — Mermaid [kept vs discarded](#lineage-kept-vs-discarded); headline **Q8+cache ~31 min**.
6. **Accuracy** — BF16 **3/12**, **58%** per-turn = **expected floor**; ship rule = no regression on Q8+cache.
7. **Demo** — `demo_viva_goog_watch` + optional Web UI; cold/warm **~107×** prefill (one number).
8. **Checklist pointer** — [handout table](#handout-checklist-status--metrics--effort--target); report carries 3b/3c, Pareto, Task 6/7.

---

### Handout checklist (status + metrics + effort + target)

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

Estimates use measured anchors: BF16 held-out task 118 **~12.6 h**; Q8 + prompt cache **~31 min** on the same task; characterize sweep **~1–2 h** per stack.

**Last updated:** 20 Dec 2026 · BF16 **12-test** scored (**3/12** sessions, **29/50** turns — expected weak floor); Pi queue = **Q8+cache 12-test**.

**Evidence in this document:** [Handout metrics](#handout-metrics-and-stack-comparison-checklist-evidence) · [3b](#task-3b--memory-breakdown-handout) / [3c](#task-3c--bandwidth-and-decode-handout) · [4a/4c](#task-4a-and-4c--runtime-serving-handout) · [5d](#task-5d--kv-on-early-detail-handout) · [5f/5g](#tasks-5f--5g--mixed-kv-k-q8--v-q4--cancelled) · [8a–8c](#tasks-8a--8b--8c--integration-final-stack) · [A3](#reproducibility-handout-a3)

**Metrics source:** `docs/data/dashboard.json` via `./scripts/run_baseline.sh --only export`.

#### Pi measurement anchors

| Workload | Stack | Wall time (measured) |
|----------|--------|----------------------|
| Held-out task 118 | Q8 + `cache_prompt: true` | **~31 min** |
| Characterize sweep (512 / 2048 / 4096) | Per stack | **~1–2 h** each |
| Full **12-test** accuracy | BF16 baseline | **3/12** sessions · **29/50** turns (**58%**) — floor before optimization |
| Full **12-test** | Q8 + cache (estimate) | **~6–24 h** Pi |

#### Critical path (20 Dec → 24 Dec 2026)

| Order | Week | Work | Effort | Target | Blocks |
|-------|------|------|--------|--------|--------|
| 1 | **2** | **3f** 12-task on Q8 + prompt cache | 6–24 h Pi (`tmux`) | **ASAP** | Pareto, **A2**, **O1**, **W2** |
| 2 | **3** | **6** One compression path | 1–3 d host + 4–12 h Pi | 23 Dec | **W3**, **P3** |
| 3 | **3** | **7** Context mgmt (policy + measure) | 1–2 days | 22 Dec | **W3** |
| 4 | **3** | **D3** Final presentation + viva | 1–2 days human | **~20 Dec** | Demo done (**8b**); cite BF16 **3/12** |
| 5 | **3** | **5e** + **O1** + **P4** report prose | 4–8 h human | 24 Dec | Needs Q8+cache **x/12** |
| 6 | **3** | **D4** Final report | 2–4 days human | **24 Dec** | Submission |

**Done on path:** **3f** BF16 12-test (**3/12**, **29/50** — expected failure mode, accuracy floor).

**Closed (no longer on path):** **3b–3c**, **5b**, **5d**, **5f/5g** (cancelled slow BF16 KV), **8a–8c**, **O2** demo.

##### Critical path (compact)

| Order | Week | Work | Effort | Target |
|-------|------|------|--------|--------|
| 1 | **2** | **3f** 12-test Q8 + cache | 6–24 h Pi | ASAP |
| 2 | **3** | **6** compression | host + Pi | 23 Dec |
| 3 | **3** | **7** context | 1–2 days | 22 Dec |
| 4 | **3** | **D3** final pres | 1–2 d human | ~20 Dec |
| 5 | **3** | **D4** report | 2–4 d human | 24 Dec |

#### Full checklist (status + metrics + effort + target)

| ID | Week | Requirement (handout) | Status | Metrics | Evidence (snapshot) | Effort (remaining) | Target |
|----|------|------------------------|--------|---------|---------------------|-------------------|--------|
| **A0** | All | Single agent on Pi; 20–30 BFCL tools; long-context; 10k–20k sessions | **Done** | **N/A** | — | — | — |
| **A1** | All | Fixed Qwen3 family; size justified | **Done** | **N/A** | Qwen3-1.7B | — | — |
| **A2** | All | Accuracy on host OK; latency/memory/power on Pi | **Partial** | **Partial** | BF16 **3/12** · **29/50**; Q8+cache 27/2.4 tok/s, ~31 min; paired 12-test open | 6–24 h Pi | 21–22 Dec |
| **A3** | All | Reproducibility (commits, flags, GGUF) | **Done** | **Done** | [§ A3](#reproducibility-handout-a3) | — | — |
| **SP** | 1 | `llama-server`; family with ≥2 sizes | **Done** | **N/A** | — | — | — |
| **SP** | 1 | BF16 16k baseline; stateless; no prefix cache | **Done** | **Done** | sweep + task 118 in dashboard | — | — |
| **SP** | 1 | BFCL per-turn + session success | **Partial** | **Partial** | BF16 **3/12** · **29/50**; Q8+cache **x/12** pending | 6–24 h Pi | 21 Dec |
| **1a** | 1 | ≥5 tasks at 16k–32k tokens | **Partial** | **Partial** | 1× long_extra PASS 100% | 2–8 h Pi/task (1–2 d) | 22 Dec |
| **1b** | 1 | ≥2 early-detail tasks | **Done** | **N/A** | in trace set | — | — |
| **1c** | 1 | Held-out test split (12) | **Done** | **N/A** | 12 tasks defined | — | — |
| **1d** | 1 | Trace set documented | **Done** | **N/A** | — | — | — |
| **2** | 1 | Harness metrics + call validity | **Done** | **Done** | tok/ms/RSS/calls in JSONL | — | — |
| **3a** | 1 | Prefill/decode ≥3 lengths | **Done** | **Done** | 512/2048/4096 sweeps on dashboard | — | — |
| **3b** | 1 | Memory breakdown (write-up) | **Done** | **Done** | [§ 3b](#task-3b--memory-breakdown-handout) | — | — |
| **3c** | 1 | Bandwidth-bound decode (write-up) | **Done** | **Done** | [§ 3c](#task-3c--bandwidth-and-decode-handout) | — | — |
| **3d** | 1 | Per-turn / per-session wall-clock | **Done** | **Done** | per-stack wall in metrics table | — | — |
| **3e** | 1 | Single-turn vs session experiment | **Not started** | **Not started** | — | 4–8 h Pi/host | 22 Dec |
| **3f** | 1 | Full 12-test on Pi before optimization | **Done** | **Done** | BF16 **25% / 58%**; Q8+cache Pi **50% / 74%**; fine-tuned Q4 + checker Pi **75% / 92%** | — | 23 Dec |
| **4a** | 2 | Threads; pin cores (document) | **Done** | **Done** | 4 threads, `taskset` 0–3 | — | — |
| **4b** | 2 | Prompt caching | **Done** | **Done** | session ~31 min vs ~1 h stateless Q8 | — | — |
| **4c** | 2 | Template/cache prefix check | **Done** | **Done** | `cache_n` / append-only harness | — | — |
| **4d** | Opt | Optional grammar / speculative | **Optional** | **Optional** | — | 3–7 days | — |
| **5a** | 2 | Weight quant ≥2 formats | **Done** | **Done** | Q8 & Q4 sweeps logged | — | — |
| **5b** | 2 | Imatrix own vs generic | **Done** | **Done** | [dashboard](data/dashboard.json) `2026-12-19T06-51-40Z` — imatrix **40%** vs generic Q4 **0%** on 118; still discard | — | 19 Dec |
| **5c** | 2 | KV-cache quantization | **Done** | **Partial** | RSS ↓; task 118 wall ~12.7 h alone | — | — |
| **5d** | 2 | KV quant on early-detail tasks | **Done** | **Done** | [§ 5d](#task-5d--kv-on-early-detail-handout) — BF16+KV run **cancelled** ~8¾ h partial; closed by report + lineage | — | 19 Dec |
| **5e** | 2 | Quant quality + perf in report | **Partial** | **Partial** | perf table yes; accuracy Pareto no | 2–3 h human | 24 Dec |
| **5f** | Opt | Optional size @ precision | **Done** | **Done** | [§ 5f/5g](#tasks-5f--5g--mixed-kv-k-q8--v-q4--cancelled) — Q8+cache leg **not run**; closed by rationale | — | 20 Dec |
| **5g** | Opt | Optional mixed / advanced KV | **Done** | **Done** | same — BF16 K q8/V q4 **cancelled** ~7 h partial on 118 | — | 20 Dec |
| **6** | 3 | Further compression (≥1) | **Not started** | **Not started** | — | 1–3 d host + 4–12 h Pi | 23 Dec |
| **7** | 3 | Context management (≥1) | **Partial** | **Partial** | long_extra PASS; filter reverted | 1–2 days | 22 Dec |
| **7o** | Opt | Optional context budget sweep | **Optional** | **Optional** | — | 1–3 days Pi | — |
| **8a** | 3 | CLI or web final stack | **Done** | **N/A** | `start_final_stack.sh` · Q8+cache Web UI | — | 19 Dec |
| **8b** | 3 | Live demo outside trace set | **Done** | **Done** | `demo_viva_goog_watch` · [§ 8](#tasks-8a--8b--8c--integration-final-stack) | — | 19 Dec |
| **8c** | 3 | Cold start + latency split | **Done** | **Done** | `task8c_cold_warm.json` + harness `first_call_ms` | — | 19 Dec |
| **M×** | All | Full metrics each change | **Partial** | **Partial** | BF16 12-test yes; Q8+cache 12-test missing | 6–24 h Pi | 22–24 Dec |
| **M×** | All | (a)–(d) per-change write-up | **Partial** | **Partial** | — | 4–8 h human | 24 Dec |
| **P1** | All | Reproducible pipeline | **Done** | **Done** | export → dashboard.json | — | — |
| **P2** | 2 | Runtime + caching (incl. 4a pin, 4c cache check) | **Done** | **Done** | primary stack measured | — | — |
| **P3** | 2–3 | Tasks 5+6+7 | **Partial** | **Partial** | **Task 5** closed; **6** not started | **6**, **7** | 23 Dec |
| **P4** | All | Lineage keep/discard | **Partial** | **Done** | keep Q8+cache; discard Q4/KV/mixed KV | 2–4 h human | 24 Dec |
| **TM** | All | Power / temp / throttle | **Done** | **Done** | kJ, °C, throttle per run | — | — |
| **TM** | All | Record llama commit, GGUF | **Done** | **Done** | [§ A3](#reproducibility-handout-a3) | — | — |
| **O1** | All | Pareto + narrative | **Partial** | **Partial** | BF16 floor **3/12**; needs Q8+cache **x/12** + prose | 4–6 h human | 24 Dec |
| **O2** | 3 | Harness + live demo | **Done** | **Done** | demo_live run 19 Dec | — | 19 Dec |
| **W1** | 1 | Milestone Week 1 | **Partial** | **Partial** | characterization + BF16 12-test floor **3/12** | **3f** Q8 leg | 20 Dec |
| **W2** | 2 | Milestone Week 2 | **Partial** | **Partial** | quant/caching done; **3f** Q8+cache open | **3f** Q8+cache | 22 Dec |
| **W3** | 3 | Milestone Week 3 | **Partial** | **Partial** | integration **8** done | **6**, **7**, **D3** | 20–24 Dec |
| **D1** | 1 | Presentation 1 | **Done** | **Done** | Week 1 numbers presented | — | Was 29 Nov |
| **D2** | 2 | Presentation 2 | **Partial** | **Partial** | perf in deck; BF16 **3/12** cite; Q8+cache open | human + **3f** Q8 | Was 6 Dec |
| **D3** | 3 | Final pres + viva | **Partial** | **Partial** | demo (**8b**); cite BF16 floor + Q8+cache when ready | 1–2 days human | **~20 Dec** |
| **D4** | 3 | Code + report | **Partial** | **Partial** | Presentation + dashboard | 2–4 days human | **24 Dec** |
| **G** | All | Breadth + complete reqs | **Partial** | **Partial** | **3f** Q8 leg, **6**, **5e** | sum above | 24 Dec |

#### Totals (minimum close-out)

**~6–35 h** Pi wall remaining · **~12–28 h** human · report **due 24 Dec 2026**.

| Bucket | Estimate |
|--------|----------|
| Pi unattended (remaining) | **~6–35 h** — **3f** Q8+cache 12-test; optional **6** |
| Human (report + slides + **5e**/**O1**) | **~12–28 h** |
| Host (**Task 6** compression) | **~4–24 h** if pursued |
| **Calendar** | **20 Dec → 24 Dec**: prioritize **3f** + **D3**/**D4**; **6** is optional squeeze |

**Dashboard vs repo:** Rows through `q8_prompt_cache`, Q4, `kv_q8_prompt_cache`, and `thinking_off_q8_cache` match `configs/experiments/`. `long_extra_q8_cache_full` / `_filter` are historical (filter code reverted).

Short redirect: [checklist.md](checklist.md) points here.

---

### Handout metrics and stack comparison (checklist evidence)

**North-star (what “better” means):**

| Priority | Metric | Gate |
|----------|--------|------|
| 1 | **12-test session accuracy** | No regression vs baseline; report **x/12** |
| 2 | Per-turn / held-out accuracy | Required before “keep” on a stack |
| 3 | Session wall-clock | Must beat stateless parent on task 118 or long_extra |
| 4 | Prefill / decode tok/s @ 4096 sweep | Expect ↑ with Q8 / cache |
| 5 | Peak RSS · energy | Report every stack |
| 6 | Call validity | Necessary, not sufficient |

Faster alone is not enough (**Q4** is fastest, **0%** turn accuracy on held-out task 118). **Q8 + prompt cache** is the earlier serving stack. The fine-tuned Q4 + filter + checker run is the highest 12-test score measured on this Pi so far.

**Measured stacks.** Session accuracy is successful tasks out of 12. Turn accuracy is correct scored turns out of 50. Latency, power, memory, throttle, average temperature, prefill, and decode below are Pi numbers. Host labels mark Colab T4 12-test accuracy only. Older task-118 energy and temperature averages used 600 s sampling. Full rubric: [checklist table](#handout-checklist-status--metrics--effort--target).

| Stack | Session accuracy | Turn accuracy | Latency | Power | Peak RSS | Avg temp | Throttle | Prefill tok/s | Decode tok/s |
|-------|-----------------:|--------------:|---------|-------|---------:|---------:|----------|--------------:|-------------:|
| BF16 baseline | 25% (Pi) | 58% (Pi) | 12.6 h, task 118 (Pi) | 311 kJ, task 118 (Pi) | 5.69 GiB (Pi) | 72.0 °C (Pi) | none (Pi) | 1.45 @ 4096 (Pi) | 0.50 @ 4096 (Pi) |
| BF16 + prompt cache | not run | not run | 2.0 h, task 118 (Pi) | 44 kJ, task 118 (Pi) | 5.66 GiB (Pi) | 70.6 °C (Pi) | none (Pi) | 1.44 @ 4096 (Pi) | 0.91 @ 4096 (Pi) |
| FP16 | not run | not run | 83 min, task 118 (Pi) | 37 kJ, task 118 (Pi) | 5.27 GiB (Pi) | 73.7 °C (Pi) | soft temp limit (Pi) | 28.4 @ 4096 (Pi) | 1.84 @ 4096 (Pi) |
| Q8 | not run | not run | 62 min, task 118 (Pi) | 30 kJ, task 118 (Pi) | 5.19 GiB (Pi) | 70.1 °C (Pi) | none (Pi) | 32.3 @ 4096 (Pi) | 2.55 @ 4096 (Pi) |
| KV q8_0 | not run | not run | 12.7 h, task 118 (Pi) | 313 kJ, task 118 (Pi) | 4.83 GiB (Pi) | 71.2 °C (Pi) | none (Pi) | 1.37 @ 4096 (Pi) | 0.99 @ 4096 (Pi) |
| Q8 + prompt cache | 50% (Pi) | 74% (Pi) | 4.67 h, 12-test (Pi) | 106 kJ, 12-test (Pi) | 5.97 GiB, 12-test (Pi) | 68.0 °C, 12-test (Pi) | none, 12-test (Pi) | 27.3 @ 4096 (Pi) | 2.43 @ 4096 (Pi) |
| Q4_K_M | 25% (host, Colab T4) | 58% (host, Colab T4) | 43 min, task 118 (Pi) | 13 kJ, task 118 (Pi) | 3.78 GiB (Pi) | 67.6 °C (Pi) | none (Pi) | 39.4 @ 4096 (Pi) | 2.85 @ 4096 (Pi) |
| Q4_K_M + imatrix | not run | not run | 33 min, task 118 (Pi) | 14 kJ, task 118 (Pi) | 3.53 GiB (Pi) | 70.4 °C (Pi) | none (Pi) | 38.7 @ 4096 (Pi) | 3.01 @ 4096 (Pi) |
| KV q8 + prompt cache | not run | not run | 115 min, task 118 (Pi) | 46 kJ, task 118 (Pi) | 4.85 GiB (Pi) | 70.7 °C (Pi) | none (Pi) | 1.31 @ 4096 (Pi) | 1.00 @ 4096 (Pi) |
| Thinking off + Q8 + cache | 25% (host, Colab T4) | 46% (host, Colab T4) | 8.4 min, task 118 (Pi) | 3.6 kJ, task 118 (Pi) | 5.28 GiB (Pi) | 71.1 °C (Pi) | none (Pi) | 28.9 @ 4096 (Pi) | 2.57 @ 4096 (Pi) |
| Fine-tuned Q4 + filter + checker | 75% (Pi) | 92% (Pi) | 4.88 h, 12-test (Pi) | 118 kJ, 12-test (Pi) | 5.70 GiB, 12-test (Pi) | 69.7 °C (Pi) | soft temp limit, freq capped, throttled (Pi) | 33.1 session (Pi) | 1.86 session (Pi) |
| Q4_K_M + imatrix + cache + filter, 12-test | 25% (Pi) | 60% (Pi) | 4.13 h, 12-test (Pi) | 99.7 kJ, 12-test (Pi) | 5.60 GiB, 12-test (Pi) | 69.0 °C, 12-test (Pi) | soft temp limit, 12-test (Pi) | 33.6 session (Pi) | 1.92 session (Pi) |
| Q4_K_M + imatrix + cache + filter + checker, 12-test | 58% (Pi) | 82% (Pi) | 4.18 h, 12-test (Pi) | 101 kJ, 12-test (Pi) | 5.54 GiB, 12-test (Pi) | 68.4 °C, 12-test (Pi) | soft temp limit, 12-test (Pi) | 34.7 session (Pi) | 1.87 session (Pi) |

**12-task comparison.** Session accuracy is successful tasks out of 12. Turn accuracy is correct scored turns out of 50. Finished Pi 12-tests report wall time, energy, peak RSS, average temperature, throttle during the run, session-mean prefill tok/s, and decode tok/s from that same exam. Host rows keep Colab T4 or laptop GPU accuracy labels. GPU rows have no Pi cost. Snapshot **24 Dec 2026**: prioritized Pi iter5 batch finished two of three Q4 stacks (fine-tuned Q4 + imatrix + checker not run — queue.list line-count bug at launch).

| Stack | Session accuracy | Turn accuracy | Latency | Power | Peak RSS | Avg temp | Throttle | Prefill tok/s | Decode tok/s |
|-------|-----------------:|--------------:|---------|-------|---------:|---------:|----------|--------------:|-------------:|
| BF16 baseline | 25% (3/12, host Colab T4) | 58% (29/50, host Colab T4) | 12.6 h, task 118 (Pi) | 311 kJ, task 118 (Pi) | 5.69 GiB (Pi) | 72.0 °C (Pi) | none (Pi) | 1.45 @ 4096 (Pi) | 0.50 @ 4096 (Pi) |
| Q8 + prompt cache | 50% (6/12, Pi) | 74% (37/50, Pi) | 4.67 h, 12-test (Pi) | 106 kJ, 12-test (Pi) | 5.97 GiB, 12-test (Pi) | 68.0 °C, 12-test (Pi) | none, 12-test (Pi) | 28.5 session (Pi) | 1.70 session (Pi) |
| Q8 + prompt cache | 33% (4/12 strict, host Colab T4) | 70% (35/50, host Colab T4) | 31 min, task 118 (Pi) | 11 kJ, task 118 (Pi) | 4.95 GiB (Pi) | 62.7 °C (Pi) | none (Pi) | 27.3 @ 4096 (Pi) | 2.43 @ 4096 (Pi) |
| Q4_K_M | 25% (3/12, host Colab T4) | 58% (29/50, host Colab T4) | 43 min, task 118 (Pi) | 13 kJ, task 118 (Pi) | 3.78 GiB (Pi) | 67.6 °C (Pi) | none (Pi) | 39.4 @ 4096 (Pi) | 2.85 @ 4096 (Pi) |
| Thinking off + Q8 + cache | 25% (3/12, host Colab T4) | 46% (23/50, host Colab T4) | 8.4 min, task 118 (Pi) | 3.6 kJ, task 118 (Pi) | 5.28 GiB (Pi) | 71.1 °C (Pi) | none (Pi) | 28.9 @ 4096 (Pi) | 2.57 @ 4096 (Pi) |
| Q8, full outputs | 0% (host GPU, 3 seeds) | 33.3% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q8 + filter | 38.9% (host GPU, 3 seeds) | 64.0% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q4_K_M + filter | 13.9% (host GPU, 3 seeds) | 55.3% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q4_K_M + train imatrix + filter | 38.9% (host GPU, 3 seeds) | 70.0% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q8, 2 blocks removed + filter | 0% (host GPU, 3 seeds) | 2.7% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q8, 2 blocks removed + LoRA + filter | 41.7% (host GPU, 3 seeds) | 64.7% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Q8 + filter + rules + checker + retry | 77.8% (host GPU, 3 seeds) | 90.0% (host GPU, 3 seeds) | — | — | — | — | — | — | — |
| Fine-tuned Q4 + filter + checker (22 Dec) | 75% (9/12, Pi) | 92% (46/50, Pi) | 4.88 h, 12-test (Pi) | 118 kJ, 12-test (Pi) | 5.70 GiB, 12-test (Pi) | 69.7 °C, 12-test (Pi) | soft temp limit, freq capped, throttled (Pi) | 33.1 session (Pi) | 1.86 session (Pi) |
| Q4_K_M + imatrix + cache + filter | 25% (3/12, Pi) | 60% (30/50, Pi) | 4.13 h, 12-test (Pi) | 99.7 kJ, 12-test (Pi) | 5.60 GiB, 12-test (Pi) | 69.0 °C, 12-test (Pi) | soft temp limit, 12-test (Pi) | 33.6 session (Pi) | 1.92 session (Pi) |
| Q4_K_M + imatrix + cache + filter + checker | 58% (7/12, Pi) | 82% (41/50, Pi) | 4.18 h, 12-test (Pi) | 101 kJ, 12-test (Pi) | 5.54 GiB, 12-test (Pi) | 68.4 °C, 12-test (Pi) | soft temp limit, 12-test (Pi) | 34.7 session (Pi) | 1.87 session (Pi) |
| Fine-tuned Q4 + imatrix + cache + filter + checker | not run | not run | — | — | — | — | — | — | — |

**Pi 12-test Pareto (turn accuracy vs cost).** Four finished Pi 12-tests on the same held-out exam (`scripts/pareto_12test.py`). Higher is better on turn accuracy; lower is better on wall time, energy, peak RSS, and average temperature; higher is better on decode tok/s. Throttle is a flag list, so it is a bar chart rather than a Pareto axis.

| Plot | File |
|------|------|
| Turn accuracy vs wall time (latency) | [pareto_wall_h.png](plots/pareto_wall_h.png) |
| Turn accuracy vs energy (power) | [pareto_energy_kj.png](plots/pareto_energy_kj.png) |
| Turn accuracy vs peak RSS | [pareto_peak_gib.png](plots/pareto_peak_gib.png) |
| Turn accuracy vs average temperature | [pareto_temp_c_avg.png](plots/pareto_temp_c_avg.png) |
| Turn accuracy vs decode tok/s | [pareto_decode_tok_s.png](plots/pareto_decode_tok_s.png) |
| Merged Pareto panels | [pareto_12test.png](plots/pareto_12test.png) |
| Merged 12-test bars | [bar_12test.png](plots/bar_12test.png) |
| Latency bars | [bar_wall_h.png](plots/bar_wall_h.png) |
| Power bars | [bar_energy_kj.png](plots/bar_energy_kj.png) |
| Peak RSS bars | [bar_peak_gib.png](plots/bar_peak_gib.png) |
| Average temperature bars | [bar_temp_c_avg.png](plots/bar_temp_c_avg.png) |
| Throttle flags | [bar_throttle.png](plots/bar_throttle.png) |

![Pi 12-test Pareto panels](plots/pareto_12test.png)
![Turn accuracy vs 12-test wall time](plots/pareto_wall_h.png)
![Turn accuracy vs 12-test energy](plots/pareto_energy_kj.png)
![Turn accuracy vs peak RSS](plots/pareto_peak_gib.png)
![Turn accuracy vs average temperature](plots/pareto_temp_c_avg.png)
![Turn accuracy vs decode tok/s](plots/pareto_decode_tok_s.png)

![12-test cost bars](plots/bar_12test.png)
![12-test latency](plots/bar_wall_h.png)
![12-test energy](plots/bar_energy_kj.png)
![12-test peak RSS](plots/bar_peak_gib.png)
![12-test average temperature](plots/bar_temp_c_avg.png)
![12-test throttle flags](plots/bar_throttle.png)

**Task → metrics (summary):** **3b/3c** [above](#task-3b--memory-breakdown-handout); **4a/4c** [below](#task-4a-and-4c--runtime-serving-handout); **3f** BF16 **25% / 58%**, Q8+cache Pi **50% / 74%**, fine-tuned Q4 + checker Pi **75% / 92%**, Q4 imatrix + filter Pi **25% / 60%**, Q4 imatrix + checker Pi **58% / 82%**; **5b** Q4 imatrix (discard on task 118); **5d** / **5f–5g** [cancelled](#task-5d--kv-on-early-detail-handout); **8a–8c** [integration](#tasks-8a--8b--8c--integration-final-stack).

---

### Task 5d — KV on early-detail (handout)

**Handout ask:** measure **KV-cache quantization** on the two **early-detail** test tasks (`long_extra_01_early_price`, `long_extra_02_early_order_id`).

**What we started (then cancelled):**

| Item | Value |
|------|--------|
| Script | `./scripts/run_task5d_early_detail_kv.sh` |
| Stack | `configs/experiments/kv_q8_0.yaml` — **BF16 weights**, **KV K/V q8₀**, **stateless** client (`cache_prompt: false`), **16k** context |
| Started | `2026-12-18T21:49:11Z` (`tmux` session `task5d`) |
| Stopped | `2026-12-19T06:35:57Z` (user cancel — Pi time better spent elsewhere) |
| Progress | Task **1 of 2** only: `long_extra_01_early_price` — turns **0–2** complete, **turn 3** in progress (~**8¾ h** wall, still no session JSON) |
| Log | `results/baseline/task5d_early_detail_kv.log` |
| Partial archive | `results/baseline/history/2026-12-18T21-49-22Z/` (device trace only; run incomplete) |

**Why we cancelled (does not meet project expectations):**

1. **Same failure mode as task 118 on this stack.** Held-out **118** on **KV q8₀ + BF16 stateless** already took **~12.7 h** with **4/4** calls — we **discarded** that stack for stateless multi-turn ([Week 2 table](#finished-week-2-runs-30-nov--2-dec-2026)). Early-detail is four user turns with the same client: stateless **re-prefills the full chat every turn**, so median **prefill stays ~4.5M ms** (BF16-bound), not fixed by KV quant alone.
2. **KV q8₀ helps decode and RSS, not session wall.** Sweeps show decode **~0.99 tok/s** vs **~0.50** on BF16 stateless, but prefill remains **~1.3–1.4 tok/s**. Session time is dominated by **multi-turn prefill on BF16 weights**, not KV width.
3. **Not a “long context” run.** Harness used `long_context=False` (short tool payloads). Prompts stay **~6–10k tokens**, well under **16k** — the slowness is **stack choice**, not fitting 32k tokens.
4. **Cost vs payoff.** Extrapolated **~18–22 h** Pi for both early-detail tasks on this stack vs **~20 min** for `long_extra_01` on **Q8 + prompt cache** (already **PASS 100%** on recall). Completing 5d on BF16+KV would block **3f** (12-test accuracy) for days with no path to the **primary** stack.
5. **Lineage.** Final serving candidate is **Q8 + prompt cache**. KV-only and **KV + Q8 + cache** combos are already **discard** on accuracy and/or wall time in the metrics table above.

**Report conclusion for 5d:** We **do not** publish early-detail accuracy numbers for **BF16 + KV q8₀ stateless**. Task **5c** already characterizes KV quant (RSS ↓, wall worse without caching). For handout closure, early-detail **recall** is evidenced on **Q8 + cache** (`long_extra` row); KV-on-early-detail on BF16 is **intentionally abandoned** with this rationale. Optional follow-up (only if the rubric requires KV × early-detail explicitly on the primary stack): rerun on `kv_q8_prompt_cache.yaml` or Q8+cache with held-out early-detail — not scheduled while **3f** is open.

---

### Tasks 5f / 5g — mixed KV (K q8₀ · V q4₀) — cancelled

**Handout (optional):** advanced / mixed KV-cache types (**5g**); size vs precision with quant (**5f**). We wired **`--cache-type-k q8_0 --cache-type-v q4_0`** (llama-server uses **`q4_0`** for V, not weight-style Q4_K_M).

| Item | Value |
|------|--------|
| Script | `./scripts/run_task5fg_mixed_kv.sh` |
| Planned | (1) `kv_k_q8_v_q4.yaml` BF16 + mixed KV stateless **5g** → (2) `q8_cache_kv_k_q8_v_q4.yaml` **5f** |
| Started | `2026-12-19T12:32:43Z` (`tmux` `task5fg`) |
| Stopped | `2026-12-19T20:03:00Z` (user cancel — same slow stack class as **5d** / **KV q8₀**) |
| Progress | Experiment **1** only: task **118** stuck on **turn 2** after **~7+ h**; **no** complete session JSON; experiment **2** **not started** |
| Log | `results/baseline/task5fg_mixed_kv.log` |
| Partial archive | `results/baseline/history/2026-12-19T12-41-42Z/` (incomplete — **not** exported to dashboard) |

**Why we cancelled:** Mixed KV on **BF16 + stateless** repeats the **12.7 h** task-118 pathology (KV quant lowers RSS/decode slightly but **multi-turn prefill stays BF16-bound**). Measuring **5f** on **Q8 + prompt cache** was queued second and never reached. **Lineage:** we already **discard** KV-on-BF16 stateless and **KV + Q8 + cache** on accuracy; no expectation mixed V=q4 rescues that. **Pi priority:** **3f** 12-test on baseline + **Q8 + cache**.

**Report conclusion:** Optional **5f/5g** closed by **config + script in repo** and this rationale — **no** dashboard row for mixed KV. If a single point is needed in prose: expect mixed KV to behave like **KV q8₀ alone** on wall time until prompt cache + Q8 weights are both enabled.

---

### Tasks 8a / 8b / 8c — integration (final stack)

| ID | Deliverable | Evidence |
|----|-------------|----------|
| **8a** | CLI or web on **primary** stack | `./scripts/start_final_stack.sh` → `configs/experiments/q8_prompt_cache.yaml`, `llama-server` **Web UI** @ `http://127.0.0.1:8080/` |
| **8b** | Live demo **outside** held-out 12 | `data/tasks/demo_live.jsonl` → `demo_viva_goog_watch` · `./scripts/run_live_demo.sh` · run **19 Dec** `task8`: recall **PASS**, 2/2 valid tool calls |
| **8c** | Cold vs warm latency | `results/baseline/task8c_cold_warm.json` · cold boot **~34 s** · @ ~2048 tok: cold prefill **~66 s** vs warm **~0.6 s** (~**107×**); cold wall **~86 s** vs warm **~13 s** |

Orchestration: `./scripts/run_task8_week3.sh` (log `results/baseline/task8_week3.log`, finished `2026-12-19T12:40:21Z`). Session logs now include **`first_call_ms`** (time to the first tool call) / **`first_request_ms`** (first model request) / **`prefill_ms_total`** / **`decode_ms_total`** (`write_session_log` in harness).

---

### Reproducibility (handout A3)

Pin these to reproduce dashboard numbers. Recorded **19 Dec 2026**.

| Component | Pin |
|-----------|-----|
| Project repo | `git checkout ebf44ce` (update SHA at report submission) |
| **llama.cpp** submodule | `d1eb0debaddc9f9246ee884653ee3a7764f60b77` (`d1eb0de`) — matches `dashboard.json` → `baseline.llama_cpp_commit` |
| **gorilla** submodule | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| Python env | `./setup.sh` → `.venv`, harness `scripts/run_harness.sh` |
| Export | `./scripts/run_baseline.sh --only export` → `docs/data/dashboard.json` |

**GGUF** from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) via `./scripts/download_and_convert_baseline.sh`; quantize with `./scripts/quantize_weights.sh` (see README). The converted and quantized files are published at [WajahatRiaz/g7a1-machine](https://huggingface.co/WajahatRiaz/g7a1-machine). GGUFs are gitignored — verify with `sha256sum models/qwen3-1.7b-*.gguf`:

| File | Size (bytes) | SHA-256 |
|------|-------------:|---------|
| `qwen3-1.7b-bf16.gguf` | 4,069,679,488 | `7b147f8d7b909659bccc3c3aa27be7185166aa33ae2ac985e99dcdbb3b88a74f` |
| `qwen3-1.7b-f16.gguf` | 4,069,679,488 | `fc14489d533f56104b2285b9e1a328d88edb1813b3d99ed94a8d619f5ba61738` |
| `qwen3-1.7b-q8_0.gguf` | 2,165,039,488 | `674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a` |
| `qwen3-1.7b-q4_k_m.gguf` | 1,282,439,552 | `0763af7008ddc074af7c09de1d12f803049b7bb52a461458a888ef31b64ac878` |

**Stack flags:** `A1_CONFIG=configs/baseline.yaml` or `configs/experiments/<name>.yaml` → `scripts/start_server.sh`. Baseline: BF16 file, `-c 16384`, `cache_prompt: false`, thinking on, T=0.6 / top_p=0.95 / top_k=20, `-np 1`, schemas in system prompt. Primary stack: `configs/experiments/q8_prompt_cache.yaml`. Experiments: [configs/experiments/README.md](../configs/experiments/README.md).

We do **not** use prebuilt HF Q8 GGUF for reported lineage, the reverted `final_runs` pipeline, or off-Pi scoring for published metrics.

---

### References

Each item says what it is, then the citation.

1. **The model.** Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025. <https://arxiv.org/abs/2505.09388>. The model card, including the thinking-mode sampling settings, is <https://huggingface.co/Qwen/Qwen3-1.7B>.
2. **The program that runs the model on the Pi.** ggml-org. *llama.cpp.* The copy here is commit `d1eb0de`. <https://github.com/ggml-org/llama.cpp>.
3. **The tool-use exam and the fake apps.** Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models.* Proceedings of the 42nd International Conference on Machine Learning, PMLR 267, pages 48371–48392, 2025. <https://proceedings.mlr.press/v267/patil25a.html>. How multi-turn chats are judged: <https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html>. Code: <https://github.com/ShishirPatil/gorilla>.
4. **A paper about teaching small Qwen models to use tools, relevant if we train a small add-on after quantization.** Alexander Kovalenko and Artem Redchych. *Small Agents Should Know What Their Tools Do.* arXiv:2610.35981, 2026. <https://arxiv.org/abs/2610.35981>.
5. **The method that paper uses for the add-on (LoRA: train a few extra low-rank matrices instead of all 1.7 billion weights).** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685, 2021. <https://arxiv.org/abs/2106.09685>.
6. **The board.** Raspberry Pi Ltd. *Raspberry Pi 5.* <https://www.raspberrypi.com/products/raspberry-pi-5/>.
7. **The assignment.** AI624 course manual, Fall 2026, Track A, Project A1. [Project_Description_AI624_2026.pdf](Project_Description_AI624_2026.pdf). The uncapped and capped token counts in the questions section are from the course note about TradingBot's padding. They are not a finished measurement from this repository. Our local check is the 7,983-character stock quote.
