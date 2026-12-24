# Live demo UI on the Raspberry Pi

A browser page for the live demo. You type a request on a laptop, the agent runs on the Pi, and the page shows what the model is doing while it works: its thinking as it is written, every tool call and whether the checker stopped it, the answer, and the cost of each step on the board (latency, tokens per second, temperature, power, energy).

It runs the **final stack of the report** by default: fine-tuned Q4 with our imatrix, prompt cache, tool-output filter, prompt rules, checker and one retry.

## How it works

```mermaid
flowchart LR
  B[Browser on the laptop] -- "question, every 0.5 s: new events" --> U[ui/pi_demo_ui.py on the Pi]
  U -- "streamed chat request" --> L[llama-server, port 8080]
  U --> H[Project harness: checker, BFCL tools, output filter]
  U --> M[Monitor: vcgencmd every 1 s]
```

- `ui/pi_demo_ui.py` starts `llama-server` with the chosen model (through `scripts/start_server.sh`, with the 4 threads of the stack config; add `--cores 0-3` to pin them as in the measured runs) and serves the page on port 8000.
- Each question goes through the project's own harness (`scripts/run_harness.py`): the same system prompt, 30 tool schemas, checker, filter and BFCL backends as `scripts/agent_cli.py` and the report. The account and inbox are simulated, so nothing real is bought or sent.
- The only difference from the measured runs is that the model's reply is **streamed**, so the page can show the thinking word by word. The request itself is unchanged; on the laptop, the same question gave the same tool calls and the same thinking with and without streaming.
- A monitor thread reads the board once a second with the same commands as `scripts/sample_device.py`: `vcgencmd measure_temp`, `vcgencmd pmic_read_adc` (power over the rails, as in the report) and `vcgencmd get_throttled`, plus the memory of `llama-server`. Energy per model call and per turn is the average rail power in that window times its duration.

## What the page shows

| Where | What |
|---|---|
| Top bar | Status, chip temperature, power now, energy this session, last turn latency, decode speed |
| Live box, while the model works | What it is doing (reading the prompt, thinking, writing a tool call, writing the answer, running the tool), its thinking word by word, elapsed time, time to first token, tokens and tokens/s |
| After each model call | The thinking, each tool call with a *valid call* badge, calls *stopped by checker* with the reason, the tool output the model sees (click), the answer, and call time, first token, prefill (new vs cached tokens), decode, tokens/s, energy, peak temperature |
| After each turn | Latency, time to first tool call, tokens, energy, average power, peak temperature, and a bar: reading the prompt / writing / tools |
| Right panel | Session counts, average power, CPU, `llama-server` memory and peak, throttling, 15-minute charts of temperature and power |

**New session** starts again with a fresh account and inbox; the prompt cache on the server stays warm.

## One-time setup on the Pi

The Pi needs the repository already set up with `./setup.sh` (it builds `llama-server` and creates `.venv`), as for the measured runs.

1. **Get the code.** On the Pi:

   ```bash
   cd ~/g7a1-ai-edge-devices-project
   git pull origin main
   ls ui/pi_demo_ui.py
   ```

2. **Copy the fine-tuned model** (about 1.1 GB, not in git). From the laptop's Ubuntu (WSL) terminal, with the Pi's login and address in place of `PI_USER@PI_IP`:

   ```bash
   scp ~/g7a1-ai-edge-devices-project/models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf* \
       PI_USER@PI_IP:~/g7a1-ai-edge-devices-project/models/
   ```

   Then check it on the Pi; the two hashes must match:

   ```bash
   sha256sum models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf
   cat models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf.sha256
   ```

   Skip this step if the model is already there from the 12-task run (`docs/pi_ft_q4_checker_guide.md`).

3. **Check the board readings work** (they should print a temperature and a list of rails):

   ```bash
   vcgencmd measure_temp
   vcgencmd pmic_read_adc | head -3
   ```

   If `vcgencmd` says permission denied, add the user to the `video` group (`sudo usermod -aG video $USER`) and log in again.

4. **Allow the page through the firewall**, only if one is enabled: `sudo ufw allow 8000`.

## Run it

On the Pi, from the repository root:

```bash
pkill -f llama-server              # the UI starts its own server on port 8080
.venv/bin/python ui/pi_demo_ui.py
```

It prints `Starting llama-server ...`, then `Server ready in N s` and `Demo UI: http://<pi-ip>:8000`. Find the Pi's address with `hostname -I`, and open `http://PI_IP:8000` in a browser on a laptop on the same network (or `http://127.0.0.1:8000` on the Pi itself).

Click an example question or type your own. **Ctrl+C** stops both the page and `llama-server`.

Options:

| Option | Effect |
|---|---|
| `--stack final` | Default. Tuned Q4 + checker, the final system |
| `--stack q4` | Q4 with imatrix + checker, not fine-tuned (needs `models/qwen3-1.7b-q4_k_m_imatrix_train.gguf`) |
| `--stack q8` | Q8 + prompt cache, the fast stack of Stage 1 (needs `models/qwen3-1.7b-q8_0.gguf`) |
| `--attach` | Use a `llama-server` that is already running instead of starting one |
| `--port 8000` | Port of the page |
| `--cores 0-3` | CPU list for `taskset` |

## How long it takes on the Pi

From the Pi measurements in the report (tuned Q4 with imatrix):

- The prompt starts at about 6,600 tokens (system message and 30 tool schemas). The Pi reads about 40 tokens/s, so **the first question waits 2–3 minutes** before the first token. After that the prompt is cached and each call reads only the new tokens (about 50).
- At this prompt length the Pi writes about **2 tokens/s**. A short answer with its thinking is 200–400 tokens.

| Question | Expected time on the Pi |
|---|---|
| First question after start, e.g. "What is my account balance?" | about 4–5 min |
| Later one-step questions | about 2–3 min |
| "Show my latest order, then send its details to Catherine" (6 model calls) | about 15 min |

On the laptop (WSL) the last question took 117 s; the Pi is slower because it has 4 cores and much less memory bandwidth (Section IX of the report).

## For the viva

1. Start the UI about 10 minutes before the demo and ask one warm-up question, so the prompt is already cached.
2. Use one-step questions: "What is my account balance?", "Add NVDA to my watchlist and tell me its current price."
3. Keep it running between questions. *New session* resets the account but keeps the cache.
4. The UI is for the demo, not for measurements: the reported numbers come from runs with no extra processes on the Pi.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model file not found` | Step 2 did not finish. Check `ls models/` |
| `Server did not start. See results/demo/server.log` | Another `llama-server` holds port 8080: `pkill -f llama-server`, then start again. Otherwise read the log |
| Page does not open from the laptop | Try `http://127.0.0.1:8000` on the Pi. If that works, open port 8000 (step 4) and check both are on the same network |
| Temperature and power show "Pi only" | `vcgencmd` is missing or not permitted (step 3) |
| "The agent is busy" | Wait for the turn to finish; one question at a time |
| A question takes very long | Expected for multi-step questions (see the table above). The live box shows it is still writing |

## Files

| Path | Content |
|---|---|
| `ui/pi_demo_ui.py` | The page, the streamed model call and the board monitor. Python standard library plus `requests` and `yaml`, both already in `.venv` |
| `results/demo/` | Written while it runs: the generated config and `server.log`. Ignored by git |
