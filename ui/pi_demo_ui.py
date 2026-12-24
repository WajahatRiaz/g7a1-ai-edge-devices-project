#!/usr/bin/env python3
"""Browser demo of the A1 agent running on the Raspberry Pi 5.

Run it on the Pi from the repository root (see ui/README.md for the full setup):

    .venv/bin/python ui/pi_demo_ui.py                 # final stack: tuned Q4 + checker
    .venv/bin/python ui/pi_demo_ui.py --stack q8      # Q8 + prompt cache
    .venv/bin/python ui/pi_demo_ui.py --attach        # use a llama-server already running

Open http://<pi-ip>:8000 on a laptop on the same network and type a request. The page shows,
live while the model works:
  - what it is doing now: reading the prompt, thinking, writing a tool call, answering
  - its thinking, word by word as it is written
  - every tool call, whether it is valid, calls the checker stopped and why, the tool output
  - per model call: time to first token, prefill, decode, tokens/s, energy, peak temperature
  - per turn: latency, time to first tool call, energy, average power, peak temperature
  - the Pi: temperature, power, energy, memory, throttling, with charts

The agent, tools, checker and scoring are the project's own harness (scripts/run_harness.py),
the same code as scripts/agent_cli.py. The only difference is that the model's reply is
streamed so the page can show it while it is written; the request sent is the same.
"""

import argparse
import json
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue

import requests
import yaml

# This file lives in ui/; the harness, server manager and demo task are in scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agent_cli import demo_task  # noqa: E402
from managed_server import local_server  # noqa: E402
from run_harness import ROOT, make_harness  # noqa: E402
from a1_agent.parse import parse_tool_calls  # noqa: E402

BASE = ROOT / "configs/experiments/q8_prompt_cache.yaml"
FILTER = {"context_policy": "filter", "output_budget": 4000, "long_context": True}
STACKS = {
    # The final system of the report: fine-tuned Q4 with imatrix, prompt cache, filter, rules, checker, retry.
    "final": ("Tuned Q4 + checker", "models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf",
              {**FILTER, "rules": True, "checker": True, "nudge": True}),
    "q4": ("Q4 + checker", "models/qwen3-1.7b-q4_k_m_imatrix_train.gguf",
           {**FILTER, "rules": True, "checker": True, "nudge": True}),
    "q8": ("Q8 + cache", None, {}),
}


def build_config(stack):
    label, gguf, client = STACKS[stack]
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg["name"] = f"demo_ui_{stack}"
    if gguf:
        cfg["gguf"] = gguf
        cfg.update(context_size=16384, context_size_max=16384)
    cfg["client"].update(client)
    cfg.setdefault("pi_scenarios", {}).setdefault("export", {})["git_push"] = False
    path = ROOT / "results/demo" / f"demo_ui_{stack}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return label, cfg, path


# ---------------------------------------------------------------- Pi monitor

def sh(*cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        return out.stdout if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


class Monitor:
    """Samples the board once a second, the same rails and readings as scripts/sample_device.py."""

    def __init__(self, interval=1.0):
        self.interval, self.lock = interval, threading.Lock()
        self.samples = deque(maxlen=3600)  # (t, temp_c, power_w), one hour
        self.latest = {}
        self.energy_j, self.t_start = 0.0, time.time()
        self._cpu = None
        threading.Thread(target=self.run, daemon=True).start()

    def read(self):
        temp = re.search(r"temp=([0-9.]+)", sh("vcgencmd", "measure_temp"))
        temp = float(temp.group(1)) if temp else None
        if temp is None:
            try:
                temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
            except (OSError, ValueError):
                pass
        amps, volts = {}, {}
        for name, kind, value in re.findall(r"(\S+)_[AV]\s+(current|volt)\(\d+\)=([0-9.eE+-]+)",
                                            sh("vcgencmd", "pmic_read_adc")):
            (amps if kind == "current" else volts)[name] = float(value)
        power = sum(volts[k] * a for k, a in amps.items() if k in volts) or None
        thr = re.search(r"0x[0-9a-fA-F]+", sh("vcgencmd", "get_throttled"))
        thr = int(thr.group(0), 16) if thr else 0
        rss = hwm = None
        for p in Path("/proc").iterdir():
            try:
                if p.name.isdigit() and (p / "comm").read_text().strip() == "llama-server":
                    for line in (p / "status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            rss = int(line.split()[1]) / 2**20
                        elif line.startswith("VmHWM:"):
                            hwm = int(line.split()[1]) / 2**20
            except OSError:
                pass
        cpu = None
        try:
            f = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
            idle, total = f[3] + f[4], sum(f)
            if self._cpu and total > self._cpu[1]:
                cpu = 100 * (1 - (idle - self._cpu[0]) / (total - self._cpu[1]))
            self._cpu = (idle, total)
        except (OSError, ValueError, IndexError):
            pass
        return {"temp": temp, "power": power, "rss": rss, "hwm": hwm, "cpu": cpu,
                "throttled": bool(thr & 0xF), "throttled_boot": bool(thr & 0xF0000)}

    def run(self):
        last = None
        while True:
            now, r = time.time(), self.read()
            with self.lock:
                if last is not None and r["power"] is not None:
                    self.energy_j += r["power"] * (now - last)
                last = now
                self.samples.append((now, r["temp"], r["power"]))
                self.latest = {**r, "clock": time.strftime("%H:%M:%S")}
            time.sleep(self.interval)

    def window(self, t0, t1):
        """Energy (J), average power (W) and peak temperature between two times."""
        with self.lock:
            inside = [s for s in self.samples if t0 <= s[0] <= t1]
            if not inside:  # a call shorter than one sample: use the nearest sample
                inside = sorted(self.samples, key=lambda s: abs(s[0] - (t0 + t1) / 2))[:1]
        powers = [s[2] for s in inside if s[2] is not None]
        temps = [s[1] for s in inside if s[1] is not None]
        avg = sum(powers) / len(powers) if powers else None
        return {"energy_j": avg * (t1 - t0) if avg is not None else None, "avg_w": avg,
                "peak_temp": max(temps) if temps else None}

    def history(self, seconds=900):
        with self.lock:
            t_end = self.samples[-1][0] if self.samples else time.time()
            return [{"t": round(s[0] - t_end, 1), "temp": s[1], "power": s[2]}
                    for s in self.samples if s[0] >= t_end - seconds][::2]


# ---------------------------------------------------------------- streamed model call

def streaming_chat(client, live):
    """Same request as LlamaServerClient.chat, streamed so the page can show the reply as it is written."""

    def chat(messages, *, tools=None, tool_choice=None):
        body = {"messages": messages, "temperature": client.temperature, "top_p": client.top_p,
                "top_k": client.top_k, "max_tokens": client.max_tokens, "cache_prompt": client.cache_prompt,
                "stream": True, "stream_options": {"include_usage": True}}
        if client.seed is not None:
            body["seed"] = client.seed
        if client.chat_template_kwargs:
            body["chat_template_kwargs"] = client.chat_template_kwargs
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        reasoning, content, calls, usage, timings = [], [], {}, {}, {}
        t0 = time.perf_counter()
        live.start_call(time.time())
        with requests.post(f"{client.base_url}/v1/chat/completions", json=body, stream=True,
                           timeout=client.timeout_s) as response:
            if response.status_code >= 400:
                raise requests.HTTPError(f"{response.status_code} | server: {response.text[:500]}",
                                         response=response)
            for line in response.iter_lines():
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data.strip() == b"[DONE]":
                    break
                chunk = json.loads(data)
                timings = chunk.get("timings") or timings
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        live.token("thinking", delta["reasoning_content"])
                    if delta.get("content"):
                        content.append(delta["content"])
                        live.token("answering", delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                       "function": {"name": "", "arguments": ""}})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["function"]["name"] += fn.get("name") or ""
                        slot["function"]["arguments"] += fn.get("arguments") or ""
                        live.token("calling", (fn.get("name") or "") + (fn.get("arguments") or ""),
                                   call=slot["function"]["name"])
        wall_s = time.perf_counter() - t0
        message = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = [{**c, "id": c["id"] or f"call_{i}"} for i, c in sorted(calls.items())]
        live.end_call()
        return {"message": message, "usage": usage, "timings": timings, "wall_s": wall_s,
                "raw": {}, "rendered_prompt": None}

    return chat


# ---------------------------------------------------------------- agent session

class Session:
    """One conversation with a fresh simulated account. Turns come from the browser."""

    def __init__(self, cfg, seed, monitor):
        self.monitor = monitor
        self.harness = make_harness(cfg, seed=seed)
        self.inbox, self.events, self.lock = Queue(), [], threading.Lock()
        self.busy, self.pending, self.turn = False, [], None
        self.live = {"phase": "idle"}
        self.totals = {"turns": 0, "calls": 0, "tokens": 0, "energy_j": 0.0, "model_s": 0.0}
        render = self.harness.policy.render

        def capture(tool, text):  # the tool output exactly as the model will see it
            shown = render(tool, text)
            self.pending.append(shown)
            return shown

        # OutputPolicy is a frozen dataclass; this harness owns its own copy, so shadow render on it.
        object.__setattr__(self.harness.policy, "render", capture)
        self.harness.client.chat = streaming_chat(self.harness.client, self)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # -- live state, read by the page every half second
    def start_call(self, wall_t):
        with self.lock:
            self.call_t0, self.call_first = wall_t, None
            self.live = {"phase": "reading", "since": wall_t, "text": "", "thinking": "", "tokens": 0,
                         "call": None}

    def token(self, kind, text, call=None):
        now = time.time()
        with self.lock:
            live = self.live
            if self.call_first is None:
                self.call_first = now
            live["phase"] = kind
            live["tokens"] += 1
            if kind == "thinking":
                live["thinking"] += text
            else:
                live["text"] += text
            if call:
                live["call"] = call

    def end_call(self):
        with self.lock:
            self.call_t1 = time.time()
            self.live = {"phase": "tools", "since": self.call_t1}

    def live_view(self):
        with self.lock:
            live = dict(self.live)
            first = getattr(self, "call_first", None)
        if live.get("phase") in ("reading", "thinking", "answering", "calling"):
            now = time.time()
            live["elapsed"] = now - live["since"]
            live["ttft"] = (first - live["since"]) if first else None
            gen = (now - first) if first else 0
            live["tok_s"] = live["tokens"] / gen if gen > 0.5 else None
            live["thinking"] = live.get("thinking", "")[-6000:]
            live["text"] = live.get("text", "")[-3000:]
        return live

    def emit(self, **event):
        with self.lock:
            event["i"] = len(self.events)
            self.events.append(event)

    def questions(self):
        while True:
            if self.turn:
                t = self.turn
                end = time.time()
                pi = self.monitor.window(t["wall0"], end)
                self.totals["turns"] += 1
                if pi["energy_j"] is not None:
                    self.totals["energy_j"] += pi["energy_j"]
                self.emit(type="turn_done", wall_ms=(end - t["wall0"]) * 1000, prefill_ms=t["prefill"],
                          decode_ms=t["decode"], tool_ms=t["tools"], requests=t["requests"],
                          tokens=t["tokens"], first_call_ms=t["first_call"],
                          tok_s=t["tokens"] / t["decode"] * 1000 if t["decode"] else None, **pi)
            self.busy = False
            with self.lock:
                self.live = {"phase": "idle"}
            text = self.inbox.get()
            if text is None:
                return
            self.busy = True
            self.turn = {"wall0": time.time(), "prefill": 0.0, "decode": 0.0, "tools": 0.0,
                         "requests": 0, "tokens": 0, "first_call": None}
            self.emit(type="user", text=text)
            yield [{"role": "user", "content": text}]

    def step(self, metrics, message):
        outputs, self.pending = self.pending, []
        t = self.turn
        t["requests"] += 1
        t["prefill"] += metrics.prefill_ms or 0
        t["decode"] += metrics.decode_ms or 0
        t["tools"] += metrics.tool_ms or 0
        t["tokens"] += metrics.completion_tokens or 0
        self.totals["tokens"] += metrics.completion_tokens or 0
        self.totals["model_s"] += ((metrics.prefill_ms or 0) + (metrics.decode_ms or 0)) / 1000
        content = message.get("content") or ""
        thinking = message.get("reasoning_content") or ""
        found = re.search(r"<think>(.*?)(</think>|$)", content, re.S)
        if found:
            thinking = thinking or found.group(1).strip()
            content = (content[:found.start()] + content[found.end():]).strip()
        calls = []
        for n, call in enumerate(parse_tool_calls(message)):
            args = call.get("arguments") or {}
            blocked = next((b["reason"] for b in metrics.blocked_calls
                            if b["name"] == call.get("name") and b["arguments"] == args), None)
            valid = metrics.call_validity[n] if n < len(metrics.call_validity) else {}
            problem = None
            if not valid.get("ok"):
                problem = ("unknown tool" if not valid.get("existing_tool") else
                           "; ".join(filter(None, [
                               "missing " + ", ".join(valid["missing_required"]) if valid.get("missing_required") else "",
                               "bad " + ", ".join(valid["invalid_arguments"]) if valid.get("invalid_arguments") else ""])))
            calls.append({"name": call.get("name"), "arguments": args, "valid": valid.get("ok"), "problem": problem,
                          "blocked": blocked, "output": outputs[n] if n < len(outputs) else None})
        self.totals["calls"] += len(calls)
        if calls and t["first_call"] is None:
            t["first_call"] = (time.time() - t["wall0"]) * 1000
        t0, t1 = getattr(self, "call_t0", None), getattr(self, "call_t1", None)
        first = getattr(self, "call_first", None)
        pi = self.monitor.window(t0, t1) if t0 and t1 else {}
        tok_s = (metrics.completion_tokens / metrics.decode_ms * 1000
                 if metrics.completion_tokens and metrics.decode_ms else None)
        self.emit(type="step", calls=calls, content=content.strip(), thinking=thinking.strip(),
                  nudged=metrics.nudged, prompt_tokens=metrics.prompt_tokens,
                  cached=metrics.tokens_cached, reprocessed=metrics.tokens_reprocessed,
                  tokens=metrics.completion_tokens, prefill_ms=metrics.prefill_ms,
                  decode_ms=metrics.decode_ms, tool_ms=metrics.tool_ms, tok_s=tok_s,
                  ttft_ms=(first - t0) * 1000 if first and t0 else None,
                  call_ms=(t1 - t0) * 1000 if t0 and t1 else None, **pi)

    def run(self):
        try:
            result = self.harness.run_task(demo_task(self.questions()), on_step=self.step)
            if result.error:
                self.emit(type="error", text=str(result.error))
        except Exception as exc:  # show it in the page instead of killing the server
            self.emit(type="error", text=f"{type(exc).__name__}: {exc}")
        self.busy = False
        with self.lock:
            self.live = {"phase": "idle"}
        self.emit(type="closed")

    def close(self):
        self.inbox.put(None)
        self.thread.join(timeout=30)


# ---------------------------------------------------------------- web page

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>A1 agent on Raspberry Pi 5</title>
<style>
:root{--ink:#0b1f3a;--blue:#1f5fa8;--pale:#e8f0fa;--light:#9cc3e6;--bg:#f6f8fb;--line:#dde3ea;--muted:#5b6b7f;--bad:#b3261e;--ok:#1f6b3a;--warm:#b45309}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink);display:flex;flex-direction:column}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:10px 20px;background:var(--ink);color:#fff}
header h1{font-size:17px;margin:0;font-weight:600}header .stack{font-size:13px;opacity:.85}
.top{display:flex;gap:0;background:#fff;border-bottom:1px solid var(--line)}
.top div{flex:1;padding:8px 14px;border-right:1px solid var(--line)}.top div:last-child{border-right:0}
.top .l{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}.top .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.wrap{flex:1;display:grid;grid-template-columns:1fr 310px;min-height:0}
.chat{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line)}
#log{flex:1;overflow:auto;padding:16px 20px;display:flex;flex-direction:column;gap:9px}
.user{align-self:flex-end;max-width:75%;background:var(--blue);color:#fff;padding:9px 13px;border-radius:12px 12px 2px 12px}
.answer{align-self:flex-start;max-width:85%;background:#fff;border:1px solid var(--line);padding:9px 13px;border-radius:12px 12px 12px 2px;white-space:pre-wrap}
.think{align-self:flex-start;max-width:90%;border-left:3px solid var(--light);padding:2px 0 2px 10px;color:var(--muted);font-style:italic;white-space:pre-wrap;font-size:13px}
.think summary{font-style:normal;cursor:pointer;color:var(--muted);font-size:12px}
.call{align-self:flex-start;max-width:90%;background:var(--pale);border:1px solid var(--light);border-radius:8px;padding:8px 11px;font-size:13px}
.call.blocked{background:#fbeceb;border-color:#e9b3ae}
.call code{font:12px ui-monospace,Consolas,monospace}.name{font-weight:600}
.badge{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px;background:#fff;border:1px solid var(--line)}
.badge.ok{color:var(--ok);border-color:#b7d8c2}.badge.bad{color:var(--bad);border-color:#e9b3ae}
details{margin-top:4px}summary{cursor:pointer;color:var(--muted);font-size:12px}
pre{margin:4px 0 0;max-height:220px;overflow:auto;background:#fff;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font:12px ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{align-self:flex-start;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.meta b{color:var(--ink);font-weight:600}
.note{align-self:center;font-size:12px;color:var(--muted)}.err{align-self:center;color:var(--bad)}
.timing{align-self:stretch;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.timing .row{display:flex;flex-wrap:wrap;gap:4px 18px}.timing b{color:var(--ink);font-size:13px}
.bar{display:flex;height:7px;border-radius:3px;overflow:hidden;margin:6px 0 2px;background:var(--line)}
.bar i{display:block}.p{background:var(--ink)}.d{background:var(--blue)}.t{background:var(--light)}
.legend{font-size:11px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
#live{display:none;border-top:1px solid var(--line);background:#fff;padding:10px 20px}
#live .head{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-variant-numeric:tabular-nums}
#live .phase{font-weight:600}#live .nums{font-size:12px;color:var(--muted)}
#live .stream{margin-top:6px;max-height:150px;overflow:auto;white-space:pre-wrap;font-size:13px;color:var(--muted);font-style:italic;border-left:3px solid var(--light);padding-left:10px}
#live .stream.code{font:12px ui-monospace,Consolas,monospace;font-style:normal;color:var(--ink)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;background:#aab}
.dot.on{background:var(--blue);animation:pulse 1s infinite}.dot.idle{background:var(--ok)}
@keyframes pulse{50%{opacity:.35}}
.input{border-top:1px solid var(--line);background:#fff;padding:10px 20px}
.examples{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.examples button{border:1px solid var(--light);background:var(--pale);color:var(--ink);border-radius:14px;padding:4px 10px;font-size:12px;cursor:pointer}
form{display:flex;gap:8px}input[type=text]{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:8px;font:inherit}
button.go{background:var(--blue);color:#fff;border:0;border-radius:8px;padding:0 18px;font:inherit;cursor:pointer}
button.go:disabled{background:var(--light);cursor:default}
button.reset{background:none;border:1px solid rgba(255,255,255,.5);color:#fff;border-radius:6px;padding:4px 10px;cursor:pointer}
aside{padding:14px 16px;overflow:auto;background:#fff}
aside h2{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:0 0 8px}
.kv{display:grid;grid-template-columns:1fr auto;gap:5px 10px;margin-bottom:14px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:var(--muted)}.kv span:nth-child(even){font-weight:600;text-align:right}
canvas{width:100%;height:80px;display:block;margin-bottom:12px}
@media(max-width:850px){.wrap{grid-template-columns:1fr}aside{border-top:1px solid var(--line)}.top{flex-wrap:wrap}.top div{flex:1 1 33%}}
</style></head><body>
<header><div><h1>Tool-calling agent on a Raspberry Pi 5</h1><div class="stack" id="stack"></div></div>
<button class="reset" id="reset" title="Start again with a fresh account">New session</button></header>
<div class="top">
 <div><div class="l">Status</div><div class="v" id="st"><span class="dot"></span>–</div></div>
 <div><div class="l">Chip temperature</div><div class="v" id="temp">–</div></div>
 <div><div class="l">Power now</div><div class="v" id="pow">–</div></div>
 <div><div class="l">Energy this session</div><div class="v" id="en">–</div></div>
 <div><div class="l">Last turn latency</div><div class="v" id="lat">–</div></div>
 <div><div class="l">Decode speed</div><div class="v" id="tok">–</div></div>
</div>
<div class="wrap">
<section class="chat"><div id="log"></div>
<div id="live"><div class="head"><span class="phase" id="lphase"></span><span class="nums" id="lnums"></span></div>
<div class="stream" id="lstream"></div></div>
<div class="input"><div class="examples" id="ex"></div>
<form id="f"><input type="text" id="q" placeholder="Ask the agent, e.g. What is my account balance?" autocomplete="off">
<button class="go" id="go">Send</button></form></div></section>
<aside>
<h2>Session</h2><div class="kv">
<span>Turns</span><span id="nturn">0</span><span>Model calls</span><span id="nreq">0</span>
<span>Tool calls</span><span id="ncall">0</span><span>Stopped by checker</span><span id="nblock">0</span>
<span>Tokens written</span><span id="ntok">0</span><span>Server start</span><span id="cold">–</span></div>
<h2>Raspberry Pi 5, live</h2><div class="kv">
<span>Average power, session</span><span id="avgp">–</span><span>CPU use</span><span id="cpu">–</span>
<span>llama-server memory</span><span id="rss">–</span><span>Peak memory</span><span id="hwm">–</span>
<span>Throttling</span><span id="thr">–</span></div>
<h2>Temperature, °C (last 15 min)</h2><canvas id="ct"></canvas><h2>Power, W (last 15 min)</h2><canvas id="cp"></canvas>
<div class="note" id="clock"></div></aside></div>
<script>
const $=id=>document.getElementById(id),log=$('log'),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=(v,d=1)=>v==null?'–':Number(v).toFixed(d),sec=ms=>ms==null?'–':(ms/1000).toFixed(ms<10000?2:1)+' s';
const J=j=>j==null?'Pi only':(j<1000?j.toFixed(0)+' J':(j/1000).toFixed(2)+' kJ');
let since=0,gen=0,busy=false,cnt={turn:0,req:0,call:0,block:0,tok:0};
const EX=['What is my account balance?','Add NVDA to my watchlist and tell me its current price.',
 'Buy 5 shares of AAPL at the current market price.','Show my latest order, then send its details to Catherine.'];
$('ex').innerHTML=EX.map(e=>'<button type="button">'+esc(e)+'</button>').join('');
$('ex').onclick=e=>{if(e.target.tagName==='BUTTON'){$('q').value=e.target.textContent;$('q').focus()}};
const near=()=>log.scrollHeight-log.scrollTop-log.clientHeight<80;
function add(cls,html){const stick=near(),d=document.createElement('div');d.className=cls;d.innerHTML=html;log.appendChild(d);if(stick)log.scrollTop=log.scrollHeight;return d}
function setBusy(b){busy=b;$('go').disabled=b;$('q').disabled=b;
 $('st').innerHTML='<span class="dot '+(b?'on':'idle')+'"></span>'+(b?'working':'ready');if(!b)$('live').style.display='none'}
function counts(){$('nturn').textContent=cnt.turn;$('nreq').textContent=cnt.req;$('ncall').textContent=cnt.call;$('nblock').textContent=cnt.block;$('ntok').textContent=cnt.tok}
function show(e){
 if(e.type==='user'){add('user',esc(e.text));cnt.turn++;setBusy(true)}
 else if(e.type==='step'){cnt.req++;cnt.tok+=e.tokens||0;
  if(e.thinking)add('think','<details open><summary>How the model thought ('+e.thinking.split(/\s+/).length+' words)</summary>'+esc(e.thinking)+'</details>');
  for(const c of e.calls){cnt.call++;if(c.blocked)cnt.block++;
   const badge=c.blocked?'<span class="badge bad">stopped by checker</span>':
     (c.valid?'<span class="badge ok">valid call</span>':'<span class="badge bad">invalid'+(c.problem?': '+esc(c.problem):'')+'</span>');
   add('call'+(c.blocked?' blocked':''),'<span class="name">'+esc(c.name)+'</span>'+badge+
    '<div><code>'+esc(JSON.stringify(c.arguments))+'</code></div>'+
    (c.blocked?'<div><b>Why:</b> '+esc(c.blocked)+'</div>':'')+
    (c.output!=null?'<details><summary>tool output the model sees</summary><pre>'+esc(c.output)+'</pre></details>':''))}
  if(e.content)add('answer',esc(e.content));
  if(e.nudged)add('note','The checker asked the model to finish the task with a tool call.');
  add('meta','model call <b>'+sec(e.call_ms)+'</b> · first token '+sec(e.ttft_ms)+' · prefill '+sec(e.prefill_ms)+' ('+(e.reprocessed??'–')+' new tokens, '+(e.cached??0)+' cached) · decode '+
   sec(e.decode_ms)+' ('+(e.tokens??'–')+' tokens, '+fmt(e.tok_s,1)+' tok/s)'+(e.tool_ms!=null?' · tools '+sec(e.tool_ms):'')+
   ' · <b>'+J(e.energy_j)+'</b>'+(e.peak_temp!=null?' · peak '+fmt(e.peak_temp,1)+' °C':''));
  counts()}
 else if(e.type==='turn_done'){
  const tot=(e.prefill_ms+e.decode_ms+e.tool_ms)||1,w=v=>(100*v/tot).toFixed(1)+'%';
  add('timing','<div class="row"><span><b>Turn latency '+sec(e.wall_ms)+'</b></span><span>first tool call after '+sec(e.first_call_ms)+'</span>'+
   '<span>'+e.requests+' model call'+(e.requests>1?'s':'')+', '+e.tokens+' tokens'+(e.tok_s?' at '+fmt(e.tok_s,1)+' tok/s':'')+'</span>'+
   '<span><b>Energy '+J(e.energy_j)+'</b></span><span>average '+(e.avg_w!=null?fmt(e.avg_w,2)+' W':'–')+'</span><span>peak '+(e.peak_temp!=null?fmt(e.peak_temp,1)+' °C':'–')+'</span></div>'+
   '<div class="bar"><i class="p" style="width:'+w(e.prefill_ms)+'"></i><i class="d" style="width:'+w(e.decode_ms)+'"></i><i class="t" style="width:'+w(e.tool_ms)+'"></i></div>'+
   '<div class="legend"><i class="p"></i>reading the prompt '+sec(e.prefill_ms)+'<i class="d"></i>writing (thinking, calls, answer) '+sec(e.decode_ms)+'<i class="t"></i>tools '+sec(e.tool_ms)+'</div>');
  $('lat').textContent=sec(e.wall_ms);setBusy(false)}
 else if(e.type==='error'){add('err',esc(e.text));setBusy(false)}
}
const PH={reading:'Reading the prompt',thinking:'Thinking',calling:'Writing a tool call',answering:'Writing the answer',tools:'Running the tool, checker and filter'};
function showLive(l){
 const box=$('live');if(!busy||!l||l.phase==='idle'){box.style.display='none';return}
 box.style.display='block';
 $('lphase').innerHTML='<span class="dot on"></span>'+(PH[l.phase]||l.phase)+(l.phase==='calling'&&l.call?': '+esc(l.call):'')+'…';
 $('lnums').textContent=l.elapsed!=null?(sec(l.elapsed*1000)+(l.ttft!=null?' · first token after '+sec(l.ttft*1000):' · waiting for first token')+
   ' · '+(l.tokens||0)+' tokens'+(l.tok_s?' · '+fmt(l.tok_s,1)+' tok/s':'')):'';
 const s=$('lstream');const code=l.phase==='calling';s.className='stream'+(code?' code':'');
 const txt=(l.phase==='thinking'?l.thinking:(l.text||l.thinking||''));
 s.textContent=txt||(l.phase==='reading'?'The model is reading the conversation before it writes the first token.':'');
 s.scrollTop=s.scrollHeight;if(l.tok_s)$('tok').textContent=fmt(l.tok_s,1)+' tok/s'}
async function poll(){
 try{const r=await (await fetch('/events?since='+since+'&gen='+gen)).json();
  if(r.gen!==gen){gen=r.gen;since=0;log.innerHTML='';cnt={turn:0,req:0,call:0,block:0,tok:0};counts();
   add('note','New session: fresh trading account and inbox. The prompt cache stays warm on the server.');return poll()}
  r.events.forEach(show);since+=r.events.length;
  $('stack').textContent=r.stack+' · '+r.model;$('cold').textContent=r.cold_ms?sec(r.cold_ms):'already running';
  if(!busy&&r.busy)setBusy(true);showLive(r.live);
  $('en').textContent=J(r.session_energy_j);$('avgp').textContent=r.session_avg_w!=null?fmt(r.session_avg_w,2)+' W':'Pi only';
 }catch(e){}setTimeout(poll,500)}
function spark(id,pts,key,color){const c=$(id),r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*r;c.height=h*r;
 const g=c.getContext('2d');g.scale(r,r);const p=pts.filter(q=>q[key]!=null);
 if(p.length<2){g.fillStyle='#5b6b7f';g.font='11px system-ui';g.fillText('Shown on the Pi',4,h/2);return}
 let lo=Math.min(...p.map(q=>q[key])),hi=Math.max(...p.map(q=>q[key]));if(hi-lo<1){hi+=.5;lo-=.5}
 g.fillStyle='#5b6b7f';g.font='10px system-ui';g.fillText(hi.toFixed(1),0,10);g.fillText(lo.toFixed(1),0,h-12);
 const t0=p[0].t,t1=p[p.length-1].t||1;g.fillText(Math.round(-t0/60)+' min ago',30,h-1);
 g.strokeStyle=color;g.lineWidth=1.6;g.beginPath();
 p.forEach((q,i)=>{const x=30+(q.t-t0)/Math.max(t1-t0,1)*(w-32),y=4+(hi-q[key])/(hi-lo)*(h-20);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()}
async function stats(){
 try{const s=await (await fetch('/stats')).json();
  $('temp').textContent=s.temp==null?'Pi only':fmt(s.temp,1)+' °C';$('pow').textContent=s.power==null?'Pi only':fmt(s.power,2)+' W';
  $('rss').textContent=fmt(s.rss,2)+' GiB';$('hwm').textContent=fmt(s.hwm,2)+' GiB';$('cpu').textContent=fmt(s.cpu,0)+' %';
  $('thr').innerHTML=s.throttled?'<span style="color:#b3261e">yes</span>':(s.throttled_boot?'earlier since boot':'no');
  $('clock').textContent='Pi readings at '+s.clock;if(!busy)$('tok').textContent='idle';
  spark('ct',s.history,'temp','#1f5fa8');spark('cp',s.history,'power','#0b1f3a');
 }catch(e){}setTimeout(stats,2000)}
$('f').onsubmit=async e=>{e.preventDefault();const q=$('q').value.trim();if(!q||busy)return;$('q').value='';setBusy(true);
 const r=await fetch('/ask',{method:'POST',body:JSON.stringify({text:q})});if(!r.ok){add('err',await r.text());setBusy(false)}};
$('reset').onclick=async()=>{const r=await fetch('/reset',{method:'POST'});if(!r.ok)add('err',await r.text())};
poll();stats();
</script></body></html>"""


class App:
    def __init__(self, args, label, cfg, cold_ms, monitor):
        self.args, self.label, self.cfg, self.cold_ms, self.monitor = args, label, cfg, cold_ms, monitor
        self.gen, self.session = 0, Session(cfg, args.seed, monitor)
        self.session_start = time.time()
        self.energy_at_start = monitor.energy_j

    def reset(self):
        if self.session.busy:
            return "The agent is still answering. Wait for this turn to finish."
        self.session.close()
        self.session, self.gen = Session(self.cfg, self.args.seed, self.monitor), self.gen + 1
        self.session_start, self.energy_at_start = time.time(), self.monitor.energy_j
        return None


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/events"):
                query = dict(p.split("=", 1) for p in self.path.partition("?")[2].split("&") if "=" in p)
                s = app.session
                since = int(query.get("since", 0)) if int(query.get("gen", -1)) == app.gen else 0
                with s.lock:
                    events = s.events[since:]
                has_power = app.monitor.latest.get("power") is not None
                energy = app.monitor.energy_j - app.energy_at_start if has_power else None
                elapsed = time.time() - app.session_start
                self.reply(200, {"gen": app.gen, "events": events, "busy": s.busy, "stack": app.label,
                                 "model": Path(app.cfg["gguf"]).name, "cold_ms": app.cold_ms,
                                 "live": s.live_view(), "session_energy_j": energy,
                                 "session_avg_w": energy / elapsed if energy is not None and elapsed > 1 else None})
            elif self.path.startswith("/stats"):
                self.reply(200, {**app.monitor.latest, "history": app.monitor.history()})
            else:
                self.reply(200, PAGE, "text/html; charset=utf-8")

        def do_POST(self):
            if self.path == "/ask":
                size = int(self.headers.get("Content-Length", 0))
                text = (json.loads(self.rfile.read(size) or b"{}").get("text") or "").strip()
                if not text:
                    return self.reply(400, "Empty question", "text/plain")
                if app.session.busy or not app.session.thread.is_alive():
                    return self.reply(409, "The agent is busy or the session ended. Try New session.", "text/plain")
                app.session.busy = True
                app.session.inbox.put(text)
                self.reply(200, {"ok": True})
            elif self.path == "/reset":
                problem = app.reset()
                self.reply(409 if problem else 200, problem or {"ok": True},
                           "text/plain" if problem else "application/json")
            else:
                self.reply(404, "Not found", "text/plain")

        def log_message(self, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", choices=STACKS, default="final")
    ap.add_argument("--attach", action="store_true", help="use a llama-server that is already running")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cores", help="CPU list for taskset, e.g. 0-3")
    args = ap.parse_args()

    # Treat `kill` like Ctrl+C so the llama-server this script started is always stopped.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    label, cfg, path = build_config(args.stack)
    if not (ROOT / cfg["gguf"]).is_file():
        sys.exit(f"Model file not found: {cfg['gguf']}")
    monitor = Monitor()
    with ExitStack() as stack:
        cold_ms = None
        client = make_harness(cfg).client
        if args.attach:
            if not client.health():
                sys.exit("No llama-server answering. Start one or leave out --attach.")
            print("Using the llama-server that is already running. Make sure it serves", cfg["gguf"])
        else:
            print(f"Starting llama-server with {cfg['gguf']} ...")
            cold_ms = stack.enter_context(local_server(path, cfg, client, ROOT / "results/demo/server.log",
                                                       cores=args.cores))
            print(f"Server ready in {cold_ms / 1000:.1f} s")
        app = App(args, label, cfg, cold_ms, monitor)
        server = ThreadingHTTPServer((args.host, args.port), handler(app))
        print(f"Demo UI: http://<pi-ip>:{args.port}   (Ctrl+C stops the UI and the server)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
