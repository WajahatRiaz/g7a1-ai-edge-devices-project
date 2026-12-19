# Long Context Tool-Calling Agent

AI624 · AI on Edge Devices · Fall 2026  
Track A — Project A1 · 8 GB Raspberry Pi 5

Wajahat Riaz  
6 Dec 2026

Live charts: [wajahatriaz.github.io/g7a1-ai-edge-devices-project](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/)  
How to run it: [README.md](../README.md)  
Course handout: [Project_Description_AI624_2026.pdf](Project_Description_AI624_2026.pdf)  
**Handout checklist (status table):** [checklist.md](checklist.md) — evidence and write-ups for checklist rows live **in this document** (Tasks 3b/3c, 4a/4c, A3 reproducibility, metrics tables).

This is the talk, written for someone who has not seen the project. It has three parts. **Hardware setup** is the Raspberry Pi itself. **Software setup** is every program we install and the commands that start a run. **The project** is the experiment: a model that calls tools, why long chats are hard, and what we measure.

**Measured on the Pi and on the dashboard:**

- **Week 1 (baseline):** Nov 2026 — held-out harness + characterization sweep (BF16, `cache_prompt: false`).
- **Week 2 (optimizations):** 30 Nov – 2 Dec 2026 — four one-knob experiments plus **recommended combined stack** (Q8 weights + `cache_prompt: true`). Ten Week-2-related archives on the dashboard (through `2026-12-02T12-37-57Z`).
- **Full 12-task accuracy (baseline BF16):** started **6 Dec 2026** on the Pi (`run_test_accuracy.sh`); in progress — not on the dashboard until the harness finishes and export runs.

### Week 2 requirements — timeline (done vs incomplete)

Course milestones from the handout and this repo. **Done** items have Pi archives on the [dashboard](https://wajahatriaz.github.io/g7a1-ai-edge-devices-project/) unless noted.

| When | Requirement | Status |
|---|---|---|
| **Week 1 · due 29 Nov 2026** | Tool subset, tasks, harness on the Pi | **Done** |
| | BF16 baseline: one held-out test task + 512/2048/4096 sweep + device trace | **Done** — `2026-11-27T09-37-23Z`, `2026-11-29T05-25-53Z` |
| | Full **12-task** test split before optimization (PDF baseline) | **Incomplete** — started **6 Dec 2026**, in progress |
| **Week 2 · due 6 Dec 2026** | Change **one knob** at a time; same exam; keep or discard | **Done** (method + dashboard) |
| | 1. Prompt caching (`cache_prompt: true`) | **Done** — **keep** (`2026-11-30T11-25-16Z` / `13-23-44Z`) |
| | 2. FP16 weights | **Done** — **keep** (`2026-12-01T05-44-58Z` / `07-07-46Z`) |
| | 3. Q8 weights | **Done** — **keep** (`2026-12-01T13-57-18Z` / `14-59-32Z`) |
| | 4. KV cache `q8_0` (BF16 weights) | **Done** — **discard alone** (`2026-12-01T19-15-19Z` / `2026-12-02T07-54-34Z`) |
| | 5. Combined stack (Q8 + prompt cache) | **Done** — **primary candidate** (`2026-12-02T12-07-02Z` / `12-37-57Z`) |
| | 6. Full **12-task** accuracy on baseline | **Incomplete** — same run as Week 1 row above |
| | 7. Full **12-task** accuracy on best stack (Q8 + cache) | **Incomplete** — after baseline finishes |
| | 8. imatrix + Q4_K_M | **Incomplete** — configs/scripts in repo; not measured on Pi |
| | 9. KV q8_0 **with** prompt cache | **Incomplete** — `kv_q8_prompt_cache.yaml` |
| | 10. Early-fact long-context task (KV experiment) | **Incomplete** — `early_fact_kv_q8.yaml` |
| | 11. `long_extra` session (16k–32k band) | **Incomplete** — `long_extra_q8_cache.yaml` |
| | 12. Thinking on vs off at best stack | **Incomplete** — `thinking_off_q8_cache.yaml` |
| **Final · 20 Dec 2026** | Live demo, extra compression, context policy | **Incomplete** |
| **Report · 24 Dec 2026** | Written report matching dashboard numbers | **Incomplete** |

**Summary for 6 Dec talk:** items **1–5** under Week 2 are measured and on the dashboard; item **6** is running; items **7–12** are queued in [PENDING_RUNBOOK.md](../configs/experiments/PENDING_RUNBOOK.md).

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

The model weights are not in git. They are downloaded from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and converted locally:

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

- **Speed, memory, heat, power, and accuracy** are measured on this Pi. Scoring all 12 exam tasks on the board can take many hours (`./scripts/run_test_accuracy.sh`).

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
5. **Accuracy:** One-task timings are strong; **full 12-task** baseline scoring started **6 Dec 2026** (report when complete).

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

**Recommended serving stack:** **`configs/experiments/q8_prompt_cache.yaml`** (measured `2026-12-02T12-07-02Z` / `12-37-57Z`). Next: **12-task accuracy** on baseline (in progress) and on this stack when the baseline run finishes.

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
| (rerun) `long_extra_q8_cache_filter` | `filter`, `output_budget=8000` | **In progress** — same task `long_extra_01_early_price`, Q8 + prompt cache. |

**Lineage:** `full` long dumps at 32k → **discarded** for this hardware budget → **filter** as Task 7 mitigation. See `docs/data/decisions.csv`.

#### Commit `ffaad4e` (6 Dec 2026) — Q4 / imatrix vs the dashboard

Git commit [`ffaad4e`](https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project/commit/ffaad4ee912deb84080540ed8c922228ff37d899) (“Pushing data”) added **repository wiring only**, not new measurement JSON:

| In `ffaad4e` | On the live dashboard / this talk |
|---|---|
| `configs/experiments/q4_k_m.yaml`, `q4_k_m_imatrix.yaml` | **No rows yet** — dashboard reads `results/baseline/history/<id>/meta.json` only |
| `scripts/phase_a2_quant_extras.sh`, `build_imatrix.sh`, `run_manual_pending.sh` | Same — export runs after a finished history folder exists |
| Presentation wording (“Queued” for Q4/imatrix) | Still **queued on the Pi** until artifacts + sessions exist |

**Pi check (6 Dec):** under `models/` we have BF16, FP16, and Q8 GGUFs only — **no** `qwen3-1.7b-q4_k_m*.gguf` or `.imatrix.gguf`. **13** history folders (12 complete through Q8+cache, plus open baseline 12-task archive `2026-12-06T07-13-58Z` with no `meta.json` yet). Nothing with `improvement: weight_q4_k_m` or `weight_q4_k_m_imatrix` has been exported to `docs/data/dashboard.json`.

**To get Q4 and imatrix on GitHub Pages** (after baseline 12-task accuracy finishes or you stop that server intentionally):

```bash
./scripts/phase_a2_quant_extras.sh
./scripts/week2_run_experiment.sh configs/experiments/q4_k_m.yaml
./scripts/week2_run_experiment.sh configs/experiments/q4_k_m_imatrix.yaml
./scripts/run_baseline.sh --only export --git-push
```

Then add two rows to the summary table below (held-out wall time, validity, sweep tok/s, verdict vs Q8).

#### Versus the Week 2 handout

| Handout ask | Status |
|---|---|
| Reuse prior reading (prompt cache) | **Done** — large session-time win |
| **4a** — threads; pin cores | **Done** — `TASKSET_CPUS=0-3`, `-t 4`; see [Task 4a and 4c](#task-4a-and-4c--runtime-serving-handout) |
| **4c** — template / cache validity | **Done** — `cache_n` on probes; append-only harness; see [Task 4a and 4c](#task-4a-and-4c--runtime-serving-handout) |
| Smaller / faster weight copies | **Done** — FP16 and Q8 measured |
| KV-cache quantization | **Done** — q8_0 measured; **rejected** for our stateless harness until combined with prompt cache |
| Same exam, one knob, report metrics | **Done** — dashboard + archives |
| Full **12-task** accuracy on each stack | **Baseline in progress** (6 Dec); best stack after |
| **imatrix** + second quant tier (e.g. Q4) | **Queued** — `./scripts/phase_a2_quant_extras.sh` + `q4_k_m*.yaml` |
| Early-fact long task specifically for KV | **Queued** — `early_fact_kv_q8.yaml` |
| Thinking on vs off per stack | **Queued** — `thinking_off_q8_cache.yaml` |
| Combined **Q8 + prompt cache** | **Done** — `2026-12-02T12-07-02Z` / `12-37-57Z` |
| Full **12-task** accuracy (baseline) | **In progress** — started `2026-12-06T07-13-58Z` archive (open) |
| KV q8 **with** prompt cache | **Queued** — `kv_q8_prompt_cache.yaml` |
| **long_extra** 16k–32k session | **Queued** — `long_extra_q8_cache.yaml` |

**Runbook (Pi):** [configs/experiments/PENDING_RUNBOOK.md](../configs/experiments/PENDING_RUNBOOK.md) and `./scripts/run_manual_pending.sh`.

---

### What comes next (final milestone, 20–24 Dec 2026)

```mermaid
flowchart TD
  W2[Week 2 keeps: prompt cache, FP16, Q8]
  W2 --> C[Combined stack: Q8 or FP16 + prompt cache]
  C --> A[Full test split accuracy on baseline vs best stack]
  C --> L[long_extra 16k–32k session with success checks]
  W2 --> I[Optional: imatrix + Q4_K_M quant]
  W2 --> K2[Re-test KV quant with prompt cache on]
  W2 --> T[Thinking off vs on at best stack]
  W2 --> X[Context management policy]
  W2 --> M[Further compression: LoRA / pruning / etc.]
  X --> D[Live demo on a fresh question]
  D --> R[Written report 24 Dec 2026]
```

Priority order for the remaining weeks:

1. **`./scripts/run_test_accuracy.sh`** on **baseline** (in progress) and on **Q8 + prompt cache**.
2. **Q4_K_M** and **Q4 + imatrix** — `phase_a2_quant_extras.sh`, then the two `q4_k_m*.yaml` experiments; export dashboard.
3. **`long_extra`** — at least one session in the 16k–32k band now that single-task wall time can be ~31 min with Q8+cache.
4. **KV q8_0 with prompt cache**, early-fact KV task, thinking-off stack — see PENDING_RUNBOOK.
5. **Report** — Task 3 bandwidth paragraph; Week 2 kept/discarded table (use this document).
6. **Final milestone stretch** — context policy, further compression, live demo.

Flash attention stays on its default unless a measurement shows the server actually turned it off.

---

### Achieving Week 1 targets

The first presentation asks for: **tool subset, trace set, harness, and baseline characterized on the Pi.** That milestone is **substantially met** with the two runs above on the live dashboard. The handout’s **full** baseline bullet also wants the harness on the **entire held-out test split** before optimizations—that is the main gap before Week 2.

#### 1. Freeze what you present (no new Pi measurements)

- Use the dashboard **Held-out** and **Sweep** tabs as the Week 1 numbers.
- In this file, keep the **Finished baseline runs** section aligned with those archives.
- In the talk, state that chats well above **~10,000 tokens processed** per session on stateless BF16 are prohibitively slow (~7 h at ~1.4 tok/s for ~36k tokens); later experiments target that.

#### 2. Week 1 “done” table

| Target | Status |
|---|---|
| Tool subset + trace set | Done in repo (`configs/tool_subset.json`, `data/tasks/`) |
| Harness | Done in code; one full Pi session with per-turn logs |
| Baseline stack on Pi | BF16, 16k `-c`, thinking on, `cache_prompt: false` |
| Characterization | Done — 512 / 2048 / 4096 with power and temperature |
| Presentable story | This document + dashboard |

#### 3. Optional but recommended before Week 2 (not a blocker for calling Week 1 presented)

**Full held-out test split (12 tasks)** — run on the Pi when you have wall-clock time (overnight):

```bash
tmux new-session -d -s accuracy \
  'cd ~/g7a1-ai-edge-devices-project && ./scripts/run_test_accuracy.sh 2>&1 | tee -a results/baseline/run_test_accuracy.log'
```

Then export: `./scripts/run_baseline.sh --only export` (with `git_push: true` in `configs/baseline.yaml`, or commit `docs/data/dashboard.json` manually). Use `--limit N` or `--task-id` while debugging.

**Minimum wording for Week 1 without all 12:** “We measured the harness on the held-out **test** split (`multi_turn_long_context_118`, default `limit: 1`); full-split scoring is scheduled before optimization experiments.”

#### 4. Explicitly not a Week 1 blocker

- **16k–32k `long_extra` session** with functional success — defer until FP16 or prompt caching; tasks and checks exist in data.

#### 5. Week 2 (6 Dec 2026) — milestone status

| Item | Status |
|---|---|
| Prompt cache measured | **Done** — `2026-11-30T11-25-16Z` / `13-23-44Z`, **keep** |
| FP16 weights measured | **Done** — `2026-12-01T05-44-58Z` / `07-07-46Z`, **keep** |
| Q8 weights measured | **Done** — `2026-12-01T13-57-18Z` / `14-59-32Z`, **keep** |
| KV q8_0 measured | **Done** — `2026-12-01T19-15-19Z` / `2026-12-02T07-54-34Z`, **discard alone** |
| Q8 + prompt cache (combined) | **Done** — `2026-12-02T12-07-02Z` / `12-37-57Z`, **primary candidate** |
| Dashboard + device traces | **Done** — 12 runs live on GitHub Pages (through 2 Dec export) |
| Full 12-task baseline accuracy | **Running** since 6 Dec 2026 |
| Presentation narrative | **This section** — deliver 6 Dec 2026 |

**How we ran it:** `./scripts/week2_phase_a.sh`, then `./scripts/week2_b1_prompt_cache.sh` through `week2_b4_kv_q8_0.sh` (or the same steps manually). Artifacts: `models/qwen3-1.7b-f16.gguf`, `models/qwen3-1.7b-q8_0.gguf`.

---

### Checklist

#### Already in place

- [x] llama.cpp built on this Pi, including the server, a one-shot chat tool, the quantizer, and the importance-matrix tool
- [x] Qwen3-1.7B downloaded and saved as a BF16 GGUF, and the server is running that file
- [x] 30 tools, 26 practice tasks, 12 exam tasks, 5 extra long tasks, 2 of them held out because they depend on an early fact
- [x] Harness that checks calls, refuses prefix reuse, and puts every tool description in the instructions
- [x] Thinking left on, with Qwen's thinking-mode sampling
- [x] TradingBot's made-up padding cut in the one file both the agent and the checker use
- [x] A log of watts, degrees, throttle, and server memory for the whole command
- [x] A website that keeps runs by date
- [x] Default held-out harness task finished on the Pi (`2026-11-27T09-37-23Z`, 5/5 calls)
- [x] Three-length prefill/decode sweep with device trace (`2026-11-29T05-25-53Z`)
- [x] Report reading time, writing time, peak server memory, energy, and throttle status for those runs

#### Still open (Week 1 polish or pre–Week 2)

- [ ] Score all **12** exam tasks on the Pi (`./scripts/run_test_accuracy.sh`) — handout baseline before optimization
- [ ] One finished **16k–32k** session with functional success, or document deferral until FP16 / caching
- [x] Tasks **3b / 3c** memory and bandwidth write-up — [Task 3b](#task-3b--memory-breakdown-handout) · [Task 3c](#task-3c--bandwidth-and-decode-handout)

#### Week 2 (measured 30 Nov – 2 Dec 2026)

- [x] Experiment YAMLs and server helper (`configs/experiments/`, `read_server_config.py`, `start_server.sh` + `A1_CONFIG`)
- [x] FP16 + Q8 GGUF artifacts on the Pi
- [x] Prompt cache — held-out + sweep
- [x] FP16 weights — held-out + sweep
- [x] Q8 weights — held-out + sweep
- [x] KV cache q8_0 — held-out + sweep (discarded as a lone knob; see lineage above)
- [x] Kept vs discarded summary for the talk
- [x] Combined stack (`configs/experiments/q8_prompt_cache.yaml`) — measured Dec 2026
- [ ] Full **12-task** accuracy on baseline — **in progress** (Dec 2026)
- [ ] Full **12-task** accuracy on Q8 + cache
- [ ] imatrix + Q4_K_M (`phase_a2_quant_extras.sh`, then `q4_k_m.yaml` / `q4_k_m_imatrix.yaml`)
- [ ] KV q8 + prompt cache, early-fact KV task, `long_extra` session, thinking-off stack — see PENDING_RUNBOOK

#### Final milestone (20–24 Dec 2026)

- [ ] `long_extra` 16k–32k session with functional success
- [ ] Thinking on vs off at the chosen serving stack
- [ ] Context management policy
- [ ] One further compression method (LoRA / pruning / …)
- [ ] Live demo on a fresh question
- [ ] Written report, due 24 Dec 2026

---

### A way to give the talk

1. Part 1, the board. Name the Pi 5, 8 GB, 4 cores, and that watts and degrees come from the board itself.
2. The memory picture in Part 1. The model file is 3.8 GB. The notes are 112 KB per token. A 32k chat does not fit. We serve the PDF baseline at 16,384 tokens.
3. Part 2, the programs. Two terminals: start the server, then run the baseline. Point at the program table only if someone asks which file does what.
4. Part 3, one page. One model, tools whose replies make the chat longer, and the whole chat is reread every time.
5. The request diagram. Walk one turn: harness, server, fake app, and the power log beside it.
6. The starting settings. Full file, thinking on, Qwen's sampling, no reuse. Mention the funding task: without thinking, the model promised to add money and never called the tool.
7. The padding story. Digits become tokens. Cutting the padding brings TradingBot back toward the length the handout describes.
8. The **finished baseline**: ~12.6 h session, ~1.45 / ~0.50 tok/s sweep, 5/5 call validity. Mention the 26 Nov throttled snapshot only as a counterexample.
9. **Week 2 results:** prompt cache **2 h** (keep); FP16 **1.4 h** and Q8 **1 h** (keep); KV q8_0 alone **12.7 h** (discard). Show the sweep table — FP16/Q8 jump prefill/decode; KV helps sweep decode only.
10. **Lineage and next steps:** combined Q8 + prompt cache, full 12-task accuracy, `long_extra`, then final-milestone items from [checklist.md](checklist.md).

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

Faster alone is not enough (**Q4** is fastest, **0%** turn accuracy on held-out). **Ship Q8 + prompt cache** if **3f** shows no accuracy regression.

**Measured stacks (Q8 era; BF16/FP16 omitted):** held-out task 118 unless noted. Full status rows: [checklist.md](checklist.md).

| Stack | Verdict | tok/s @4096 | Wall | RSS | Energy | Accuracy |
|-------|---------|------------:|-----:|----:|-------:|----------|
| **Q8 + prompt cache** | **primary** | 27.3 / 2.43 | ~31 min | 4.9 GiB | 11 kJ | calls 5/5 · 12-test pending |
| Q8 stateless | compare | 32.3 / 2.55 | ~1 h | 5.2 | 30 | calls 6/6 · 12-test pending |
| Q4_K_M | discard | 39.4 / 2.85 | ~43 min | 3.8 | 13 | **FAIL 0%** |
| Q4_K_M + imatrix | discard | 38.7 / 3.01 | ~33 min | 3.5 | 14 | **FAIL 40%** (2/5) · better than generic, still not viable |
| KV+q8+cache | discard | 1.3 / 1.0 | ~1.9 h | 4.9 | 46 | **FAIL 40%** |
| KV q8₀ alone | discard | 1.4 / 0.99 | ~12.7 h | 4.8 | 313 | slow |
| thinking off + Q8+cache | discard | 28.9 / 2.57 | ~8 min | 5.3 | 4 | **FAIL 40%** |
| Q8+cache (`long_extra`) | probe | 28.4 / 2.53 | ~20 min | 6.7 | 8 | **PASS 100%** |

**Task → metrics (summary):** **3b/3c** [above](#task-3b--memory-breakdown-handout); **4a/4c** [below](#task-4a-and-4c--runtime-serving-handout); **3f** 12-test pending; **5b** Q4 imatrix measured (discard); **5d** / **5f–5g** [cancelled BF16-slow paths](#task-5d--kv-on-early-detail-handout); **8a–8c** [integration](#tasks-8a--8b--8c--integration-final-stack); **O1** after **3f**.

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

**GGUF** from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) via `./scripts/download_and_convert_baseline.sh`; quantize with `./scripts/quantize_weights.sh` (see README). GGUFs are gitignored — verify with `sha256sum models/qwen3-1.7b-*.gguf`:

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
