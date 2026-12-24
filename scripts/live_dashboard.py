#!/usr/bin/env python3
"""Live local demo dashboard for Fine-tuned Q4 + filter + checker (22 Dec).

Serves a chat UI and streams Pi metrics while the agent runs.

    ./scripts/start_live_dashboard.sh
    open http://127.0.0.1:8090/
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(
    0,
    str(ROOT / "third_party" / "gorilla" / "berkeley-function-call-leaderboard"),
)

from a1_agent.checker import EMPTY_NUDGE, NUDGE, UNFINISHED, CallChecker  # noqa: E402
from a1_agent.parse import parse_tool_calls, validate_call  # noqa: E402
from run_harness import make_harness  # noqa: E402
from sample_device import (  # noqa: E402
    llama_server_hwm_bytes,
    parse_temp_c,
    parse_throttled,
    rail_power_w,
    run_vcgencmd,
)

CONFIG_PATH = ROOT / "configs/experiments/ft_q4_checker_demo.yaml"
HTML_PATH = ROOT / "scripts/live_dashboard.html"
LOG_DIR = ROOT / "results/demo_live_dashboard"
HOST = os.environ.get("A1_DASHBOARD_HOST", "0.0.0.0")
PORT = int(os.environ.get("A1_DASHBOARD_PORT", "8090"))
SAMPLE_S = 1.0
TASK_LOG_RE = re.compile(r"task\s+(\d+)\s+\|")
PREFILL_LOG_RE = re.compile(
    r"prompt processing, n_tokens =\s*(\d+), progress =\s*([0-9.]+), t =\s*([0-9.]+) s / ([0-9.]+) tokens per second"
)
PROMPT_EVAL_RE = re.compile(
    r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens .*? ([0-9.]+) tokens per second"
)
DECODE_LOG_RE = re.compile(
    r"n_gen =\s*(\d+), tg =\s*([0-9.]+) t/s"
)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

EXAM = {
    "label": "Fine-tuned Q4 + filter + checker (22 Dec)",
    "sessions": "9/12",
    "turns": "46/50",
    "wall_h": 4.88,
    "energy_kj": 118,
    "peak_gib": 5.70,
    "decode_tok_s": 1.86,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_prefill_tokens(processed: Any, cached: Any) -> int:
    """Return tokens actually evaluated, excluding the cached prefix.

    llama.cpp stream progress reports `processed` as the current prompt length,
    which already includes cached tokens. Slot `n_prompt_tokens_processed` is
    the newly evaluated count and stays at or below that delta.
    """
    processed_n = int(processed or 0)
    cached_n = int(cached or 0)
    if cached_n > 0 and processed_n >= cached_n:
        return processed_n - cached_n
    return processed_n


def format_tok_s(rate: Any, digits: int = 1) -> str:
    if rate is None:
        return ""
    value = float(rate)
    if value >= 1000:
        return f"{value / 1000:.1f} k tok/s"
    return f"{value:.{digits}f} tok/s"


def split_reasoning(message: dict[str, Any]) -> tuple[str, str]:
    reasoning = str(message.get("reasoning_content") or "").strip()
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    content = str(content)
    if not reasoning:
        parts = [part.strip() for part in THINK_RE.findall(content) if part.strip()]
        if parts:
            reasoning = "\n\n".join(parts)
            content = THINK_RE.sub("", content)
    return reasoning, content.strip()


def llama_rss_bytes() -> int | None:
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    total = 0
    found = False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm != "llama-server":
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total += int(parts[1]) * 1024
                    found = True
    return total if found else None


def demo_task() -> dict[str, Any]:
    path = ROOT / "data/tasks/demo_live.jsonl"
    trading = None
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                trading = json.loads(line).get("initial_config", {}).get("TradingBot")
                break
    return {
        "id": "live_dashboard",
        "question": [],
        "involved_classes": ["TradingBot", "MessageAPI"],
        "initial_config": {
            "TradingBot": trading
            or {"authenticated": True, "market_status": "Open", "order_counter": 15000},
            "MessageAPI": {"current_user": "USR001"},
        },
    }


class EventBus:
    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, default=str)
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass


class LiveSession:
    def __init__(self, harness) -> None:
        self.harness = harness
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        if getattr(self, "runtime", None) is not None:
            self.runtime.close()
        self.task = demo_task()
        self.runtime = self.harness._runtime(self.task)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.harness.system_prompt}
        ]
        self.tools = self.harness._tools_for_task(self.task["involved_classes"])
        self.checker = CallChecker()
        self.turn_index = 0
        self.prev_prompt_tokens = None
        self.steps: list[dict[str, Any]] = []
        self.chat: list[dict[str, Any]] = []
        self.draft = None
        self.busy = False
        self.busy_started = None
        self.last_error: str | None = None
        self.totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prefill_ms": 0.0,
            "decode_ms": 0.0,
            "tool_ms": 0.0,
            "wall_ms": 0.0,
            "tool_calls": 0,
            "blocked_calls": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        decode_s = self.totals["decode_ms"] / 1000.0
        prefill_s = self.totals["prefill_ms"] / 1000.0
        return {
            "busy": self.busy,
            "turn_index": self.turn_index,
            "chat": self.chat,
            "draft": self.draft,
            "steps": self.steps[-40:],
            "last_error": self.last_error,
            "totals": {
                **self.totals,
                "prefill_tok_s": (
                    None
                    if prefill_s <= 0
                    else round(self.totals["prompt_tokens"] / prefill_s, 2)
                ),
                "decode_tok_s": (
                    None
                    if decode_s <= 0
                    else round(self.totals["completion_tokens"] / decode_s, 2)
                ),
            },
        }

    def ask(self, text: str, bus: EventBus) -> dict[str, Any]:
        with self.lock:
            self.busy = True
            self.busy_started = time.perf_counter()
            self.last_error = None
            APP._reset_live_rates()
            self.chat.append({"role": "user", "content": text, "t": now_iso()})
            bus.publish({"type": "chat", "chat": self.chat, "busy": True})
            try:
                reply = self._run_turn(text, bus)
                self.chat.append({"role": "assistant", "content": reply, "t": now_iso()})
                return {"ok": True, "reply": reply, "session": self.snapshot()}
            except Exception as exc:  # noqa: BLE001 - demo UI must report the error
                self.last_error = str(exc)
                self.chat.append(
                    {"role": "assistant", "content": f"Error: {exc}", "t": now_iso()}
                )
                return {"ok": False, "error": str(exc), "session": self.snapshot()}
            finally:
                self.busy = False
                self.busy_started = None
                bus.publish({"type": "session", "session": self.snapshot()})

    def _run_turn(self, text: str, bus: EventBus) -> str:
        harness = self.harness
        user_bundle = [{"role": "user", "content": text}]
        for user_msg in user_bundle:
            self.messages.append(
                {"role": user_msg["role"], "content": user_msg["content"]}
            )
        self.checker.new_turn(text)
        called = nudged = reminded = force_call = False
        stopped: list[str] = []
        reply = ""
        started = time.perf_counter()

        for _ in range(harness.max_tool_iters):
            APP._reset_live_rates()

            def on_delta(draft: dict[str, Any]) -> None:
                self.draft = draft
                progress = draft.get("prompt_progress") or {}
                if progress:
                    APP.prompt_progress = progress
                    processed = new_prefill_tokens(
                        progress.get("processed"), progress.get("cache")
                    )
                    elapsed_ms = float(progress.get("time_ms") or 0)
                    if processed > 0 and elapsed_ms >= 750:
                        APP._rate["prefill_tok_s"] = processed / (elapsed_ms / 1000.0)
                timings_now = draft.get("timings") or {}
                prompt_ms = float(timings_now.get("prompt_ms") or 0)
                if timings_now.get("prompt_per_second") and prompt_ms >= 750:
                    APP._rate["prefill_tok_s"] = float(timings_now["prompt_per_second"])
                predicted_ms = float(timings_now.get("predicted_ms") or 0)
                predicted_n = int(timings_now.get("predicted_n") or 0)
                if (
                    timings_now.get("predicted_per_second")
                    and predicted_ms >= 750
                    and predicted_n >= 3
                ):
                    APP._rate["decode_tok_s"] = float(timings_now["predicted_per_second"])
                bus.publish({"type": "draft", "draft": draft})

            resp = harness.client.chat(
                self.messages,
                tools=self.tools,
                tool_choice=("required" if force_call else harness.tool_choice)
                if self.tools
                else None,
                on_delta=on_delta,
            )
            message = resp["message"]
            self.messages.append(message)
            reasoning, visible = split_reasoning(message)
            self.draft = None
            if reasoning:
                self.chat.append(
                    {"role": "reasoning", "content": reasoning, "t": now_iso()}
                )
            calls = parse_tool_calls(message)
            if visible and calls:
                self.chat.append(
                    {"role": "assistant", "content": visible, "t": now_iso()}
                )
            bus.publish({"type": "session", "session": self.snapshot()})
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            prompt_tokens = usage.get("prompt_tokens") or 0
            completion_tokens = usage.get("completion_tokens") or 0
            prefill_ms = float(timings["prompt_ms"]) if "prompt_ms" in timings else None
            decode_ms = (
                float(timings["predicted_ms"]) if "predicted_ms" in timings else None
            )
            validity = [
                validate_call(c, harness.allowed_names, harness.schemas_by_name)
                for c in calls
            ]
            ran: list[dict[str, Any]] = []
            blocked: list[dict[str, Any]] = []
            tool_ms = None
            called = called or bool(calls)
            empty = not calls and not visible
            remind_now = harness.nudge and not calls and bool(stopped) and not reminded
            nudge_now = (
                harness.nudge and not nudged and not remind_now and (empty or not called)
            )
            if calls:
                t0 = time.perf_counter()
                for call in calls:
                    reason = harness.checker and self.checker.problem(call)
                    if reason:
                        blocked.append(
                            {
                                "name": call["name"],
                                "arguments": call.get("arguments") or {},
                                "reason": reason,
                            }
                        )
                        result = json.dumps({"error": reason})
                        if not self.checker.already_done(call):
                            stopped.append(call["name"])
                    else:
                        result = self.runtime.execute([call])[0]
                        ran.append(call)
                        stopped = [tool for tool in stopped if tool != call["name"]]
                    shown = harness.policy.render(call["name"], result)
                    if not reason:
                        self.checker.record(call, shown)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id") or call["name"],
                            "content": shown,
                        }
                    )
                    event = {
                        "type": "tool",
                        "turn": self.turn_index,
                        "name": call.get("name"),
                        "arguments": call.get("arguments") or {},
                        "blocked": bool(reason),
                        "reason": reason or None,
                        "valid": all(v.get("ok") for v in validity) if validity else None,
                        "result_preview": str(shown)[:400],
                    }
                    self.chat.append({"role": "tool", **event, "t": now_iso()})
                    bus.publish(event)
                    bus.publish({"type": "session", "session": self.snapshot()})
                tool_ms = (time.perf_counter() - t0) * 1000.0

            wall_ms = resp["wall_s"] * 1000.0
            step = {
                "turn_index": self.turn_index,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokens_cached": timings.get("cache_n"),
                "tokens_reprocessed": timings.get("prompt_n"),
                "prefill_ms": prefill_ms,
                "prefill_tok_s": timings.get("prompt_per_second"),
                "decode_ms": decode_ms,
                "decode_tok_s": timings.get("predicted_per_second"),
                "tool_ms": tool_ms,
                "wall_ms": wall_ms,
                "n_tool_calls": len(calls),
                "blocked": len(blocked),
                "nudged": nudge_now or remind_now,
                "content": visible,
                "reasoning": reasoning,
            }
            self.steps.append(step)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += int(prompt_tokens or 0)
            self.totals["completion_tokens"] += int(completion_tokens or 0)
            self.totals["prefill_ms"] += prefill_ms or 0.0
            self.totals["decode_ms"] += decode_ms or 0.0
            self.totals["tool_ms"] += tool_ms or 0.0
            self.totals["wall_ms"] += wall_ms
            self.totals["tool_calls"] += len(ran)
            self.totals["blocked_calls"] += len(blocked)
            self.prev_prompt_tokens = prompt_tokens
            bus.publish({"type": "step", "step": step, "session": self.snapshot()})

            if remind_now:
                reminded = force_call = True
                self.messages.append(
                    {"role": "user", "content": UNFINISHED.format(tool=stopped[-1])}
                )
                continue
            if nudge_now:
                nudged, force_call = True, not called
                self.messages.append(
                    {"role": "user", "content": EMPTY_NUDGE if empty else NUDGE}
                )
                continue
            force_call = False
            if not calls:
                reply = visible
                break
        else:
            reply = reply or "Tool iteration limit reached for this turn."

        self.turn_index += 1
        self.totals["wall_ms"] = max(
            self.totals["wall_ms"], (time.perf_counter() - started) * 1000.0
        )
        return reply or "(empty reply)"


class Dashboard:
    def __init__(self) -> None:
        self.cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.harness = make_harness(self.cfg, seed=1)
        self.session = LiveSession(self.harness)
        self.bus = EventBus()
        self.server_proc: subprocess.Popen | None = None
        self.server_log = LOG_DIR / "llama-server.log"
        self.ready = False
        self.load_error: str | None = None
        self.samples: deque[dict[str, Any]] = deque(maxlen=180)
        self.energy_j = 0.0
        self.last_sample_t: float | None = None
        self.peak_rss = 0
        self.vcgencmd = shutil.which("vcgencmd")
        self._stop = threading.Event()
        self.live = self._empty_live()
        self._rate = self._empty_rate()
        self.prefill_baseline: float | None = None
        self.prompt_progress: dict[str, Any] | None = None

    def start(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._boot_server, daemon=True).start()
        threading.Thread(target=self._sample_loop, daemon=True).start()

    def _boot_server(self) -> None:
        try:
            if self.harness.client.health():
                self._measure_prefill()
                self.ready = True
                self.bus.publish({"type": "status", "status": self.status()})
                return
            gguf = ROOT / self.cfg["gguf"]
            if not gguf.is_file():
                raise FileNotFoundError(gguf)
            env = os.environ.copy()
            for key in (
                "MODEL",
                "HOST",
                "PORT",
                "CTX",
                "CTX_MAX",
                "THREADS",
                "THREADS_BATCH",
                "PARALLEL",
                "A1_CPU_LIST",
                "SERVER_TIMEOUT",
            ):
                env.pop(key, None)
            env["A1_CONFIG"] = str(CONFIG_PATH)
            env["A1_WEBUI"] = "0"
            env["TASKSET_CPUS"] = env.get("TASKSET_CPUS", "0-3")
            self.server_log.parent.mkdir(parents=True, exist_ok=True)
            log = self.server_log.open("w", encoding="utf-8")
            self.server_proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts/start_server.sh")],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            deadline = time.time() + 300
            while time.time() < deadline:
                if self.harness.client.health():
                    self._measure_prefill()
                    self.ready = True
                    self.bus.publish({"type": "status", "status": self.status()})
                    return
                if self.server_proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited. See {self.server_log}")
                time.sleep(0.4)
            raise RuntimeError(f"llama-server did not become healthy. See {self.server_log}")
        except Exception as exc:  # noqa: BLE001
            self.load_error = str(exc)
            self.bus.publish({"type": "status", "status": self.status()})

    def _measure_prefill(self) -> None:
        try:
            response = requests.post(
                "http://127.0.0.1:8080/v1/chat/completions",
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": "Measure prefill speed with a short prompt. Reply with ok.",
                        }
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "cache_prompt": False,
                    "stream": False,
                },
                timeout=120,
            )
            response.raise_for_status()
            timings = (response.json() or {}).get("timings") or {}
            rate = timings.get("prompt_per_second")
            if rate:
                self.prefill_baseline = float(rate)
                self._rate["prefill_tok_s"] = self.prefill_baseline
        except (requests.RequestException, ValueError, TypeError):
            self.prefill_baseline = None

    def _sample_loop(self) -> None:
        pool = None
        try:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(max_workers=3)
            while not self._stop.is_set():
                sample = self._sample(pool)
                self.samples.append(sample)
                self.live = self._read_live()
                self.bus.publish({"type": "metrics", "metrics": self.metrics()})
                self._stop.wait(SAMPLE_S)
        finally:
            if pool is not None:
                pool.shutdown(wait=False)

    def _sample(self, pool) -> dict[str, Any]:
        power_w = temp_c = None
        throttled = {"raw": None, "now": [], "since_boot": []}
        if self.vcgencmd:
            adc_f = pool.submit(run_vcgencmd, self.vcgencmd, "pmic_read_adc")
            temp_f = pool.submit(run_vcgencmd, self.vcgencmd, "measure_temp")
            thr_f = pool.submit(run_vcgencmd, self.vcgencmd, "get_throttled")
            adc = adc_f.result()
            if adc:
                power_w = rail_power_w(adc)
            temp_c = parse_temp_c(temp_f.result())
            throttled = parse_throttled(thr_f.result())
        rss = llama_rss_bytes()
        hwm = llama_server_hwm_bytes()
        if rss:
            self.peak_rss = max(self.peak_rss, rss)
        if hwm:
            self.peak_rss = max(self.peak_rss, hwm)
        now = time.perf_counter()
        if power_w is not None and self.last_sample_t is not None:
            dt = now - self.last_sample_t
            prev = self.samples[-1]["power_w"] if self.samples else power_w
            if prev is not None:
                self.energy_j += 0.5 * (prev + power_w) * dt
        self.last_sample_t = now
        return {
            "t": now_iso(),
            "t_s": now,
            "power_w": power_w,
            "temp_c": temp_c,
            "rss_bytes": rss,
            "throttled_now": throttled["now"],
            "throttled_since_boot": throttled["since_boot"],
        }

    def metrics(self) -> dict[str, Any]:
        latest = self.samples[-1] if self.samples else {}
        return {
            "ready": self.ready,
            "load_error": self.load_error,
            "server_healthy": self.harness.client.health() if self.ready else False,
            "power_w": latest.get("power_w"),
            "temp_c": latest.get("temp_c"),
            "rss_bytes": latest.get("rss_bytes"),
            "peak_rss_bytes": self.peak_rss or None,
            "energy_j": round(self.energy_j, 1),
            "throttled_now": latest.get("throttled_now") or [],
            "throttled_since_boot": latest.get("throttled_since_boot") or [],
            "history": [
                {
                    "power_w": s.get("power_w"),
                    "temp_c": s.get("temp_c"),
                    "rss_bytes": s.get("rss_bytes"),
                }
                for s in list(self.samples)[-90:]
            ],
            "session": self.session.snapshot()["totals"],
            "last_step": self.session.steps[-1] if self.session.steps else None,
            "busy": self.session.busy,
            "live": self.live,
        }

    def _reset_live_rates(self) -> None:
        task = self._rate.get("task")
        self._rate = self._empty_rate()
        self._rate["task"] = task
        self.prompt_progress = None
        if isinstance(self.live, dict):
            self.live["prefill_tok_s"] = None
            self.live["decode_tok_s"] = None

    def _empty_rate(self) -> dict[str, Any]:
        return {
            "task": None,
            "t": None,
            "processed": 0,
            "decoded": 0,
            "prefill_started": None,
            "decode_started": None,
            "prefill_tok_s": None,
            "decode_tok_s": None,
        }

    def _empty_live(self) -> dict[str, Any]:
        elapsed = None
        if self.session.busy_started is not None:
            elapsed = time.perf_counter() - self.session.busy_started
        return {
            "phase": "idle" if not self.session.busy else "waiting",
            "processing": False,
            "prompt_tokens": None,
            "prompt_processed": None,
            "prompt_cached": None,
            "prompt_progress": None,
            "decoded_tokens": None,
            "prefill_tok_s": None,
            "decode_tok_s": None,
            "elapsed_s": elapsed,
            "label": "Idle" if not self.session.busy else "Waiting for the model",
        }

    def _read_live(self) -> dict[str, Any]:
        live = self._empty_live()
        slot = self._read_slot()
        task = slot.get("task")
        log = self._read_log_progress(task)
        now = time.perf_counter()
        if slot:
            live["processing"] = bool(slot.get("processing"))
            live["prompt_tokens"] = slot.get("prompt_tokens")
            live["prompt_processed"] = slot.get("prompt_processed")
            live["prompt_cached"] = slot.get("prompt_cached")
            live["decoded_tokens"] = slot.get("decoded_tokens")
        processed = int(live.get("prompt_processed") or 0)
        cached = int(live.get("prompt_cached") or 0)
        decoded = int(live.get("decoded_tokens") or 0)
        processed = new_prefill_tokens(processed, cached)
        live["prompt_processed"] = processed
        prompt_tokens = live.get("prompt_tokens")
        if log.get("prompt_progress") is not None:
            live["prompt_progress"] = log.get("prompt_progress")
            progress = log.get("prompt_progress")
            log_processed = log.get("prompt_processed")
            if progress and 0 < progress <= 1 and log_processed:
                estimated = int(round(log_processed / progress))
                if prompt_tokens is None or estimated > prompt_tokens:
                    prompt_tokens = estimated
                    live["prompt_tokens"] = estimated
        total_for_progress = None
        if prompt_tokens:
            total_for_progress = max(int(prompt_tokens) - cached, 1)
        if total_for_progress and processed:
            live["prompt_progress"] = min(processed / total_for_progress, 1.0)
        elif prompt_tokens and processed and live.get("prompt_progress") is None:
            live["prompt_progress"] = min(processed / prompt_tokens, 1.0)

        if task != self._rate["task"]:
            kept_prefill = self._rate.get("prefill_tok_s")
            kept_decode = self._rate.get("decode_tok_s")
            self._rate = self._empty_rate()
            self._rate["task"] = task
            if not self.session.busy:
                self._rate["prefill_tok_s"] = kept_prefill
                self._rate["decode_tok_s"] = kept_decode
        if live.get("processing") and decoded == 0 and self._rate["prefill_started"] is None:
            self._rate["prefill_started"] = now
        if decoded > 0 and self._rate["decode_started"] is None:
            self._rate["decode_started"] = now

        progress = self.prompt_progress or {}
        progress_cached = int(progress.get("cache") or 0)
        progress_processed = new_prefill_tokens(
            progress.get("processed"), progress.get("cache")
        )
        progress_ms = float(progress.get("time_ms") or 0)
        if progress_processed > processed:
            processed = progress_processed
            live["prompt_processed"] = processed
        if progress.get("total"):
            live["prompt_tokens"] = int(progress["total"])
            prompt_tokens = live["prompt_tokens"]
        if progress.get("cache") is not None:
            cached = progress_cached
            live["prompt_cached"] = cached

        prefilling = bool(self.session.busy) and decoded == 0 and (
            live.get("processing") or self.session.busy
        )
        if prefilling and self._rate["prefill_started"] is None:
            self._rate["prefill_started"] = now
        if prefilling:
            if progress_processed > 0 and progress_ms >= 750:
                self._rate["prefill_tok_s"] = progress_processed / (progress_ms / 1000.0)
            elif processed > 0 and self._rate["prefill_started"]:
                elapsed = now - self._rate["prefill_started"]
                if elapsed >= 0.75:
                    self._rate["prefill_tok_s"] = processed / elapsed
            elif (
                self._rate.get("prefill_tok_s") is None
                and self.prefill_baseline
                and cached == 0
            ):
                self._rate["prefill_tok_s"] = self.prefill_baseline
        if decoded > 0 and self._rate["decode_started"]:
            elapsed = now - self._rate["decode_started"]
            instant = None
            if self._rate["t"] is not None and decoded >= self._rate["decoded"]:
                dt = now - self._rate["t"]
                if dt >= 0.75 and decoded > self._rate["decoded"]:
                    instant = (decoded - self._rate["decoded"]) / dt
            if elapsed >= 0.75:
                average = decoded / elapsed
                self._rate["decode_tok_s"] = instant if instant is not None else average

        live["prefill_tok_s"] = self._rate.get("prefill_tok_s")
        live["decode_tok_s"] = self._rate.get("decode_tok_s")
        self._rate["t"] = now
        self._rate["processed"] = processed
        self._rate["decoded"] = decoded
        if not self.session.busy and not live.get("processing"):
            self._rate["prefill_started"] = None
            self._rate["decode_started"] = None

        if self.session.busy:
            if decoded:
                live["phase"] = "decode"
                live["label"] = (
                    f"Decoding {decoded} tokens"
                    + (
                        f" · {format_tok_s(live['decode_tok_s'], 2)}"
                        if live.get("decode_tok_s")
                        else ""
                    )
                )
            elif live.get("processing") or processed:
                total = live.get("prompt_tokens") or prompt_tokens
                shown = processed or 0
                pct = ""
                if live.get("prompt_progress") is not None:
                    pct = f" · {live['prompt_progress'] * 100:.0f}%"
                rate = (
                    f" · {format_tok_s(live['prefill_tok_s'], 1)}"
                    if live.get("prefill_tok_s")
                    else ""
                )
                live["phase"] = "prefill"
                if total and shown:
                    live["label"] = f"Prefilling {shown} / {total} tokens{pct}{rate}"
                else:
                    live["label"] = "Prefilling the tool prompt" + rate
            else:
                live["phase"] = "waiting"
                live["label"] = "Waiting for the model"
            if live.get("elapsed_s") is not None:
                live["label"] += f" · {live['elapsed_s']:.0f} s"
        return live

    def _read_slot(self) -> dict[str, Any]:
        try:
            response = requests.get("http://127.0.0.1:8080/slots", timeout=1.0)
            response.raise_for_status()
            rows = response.json()
        except (requests.RequestException, ValueError, TypeError):
            return {}
        if not rows:
            return {}
        slot = rows[0]
        nxt = (slot.get("next_token") or [{}])[0]
        return {
            "task": slot.get("id_task"),
            "processing": slot.get("is_processing"),
            "prompt_tokens": slot.get("n_prompt_tokens"),
            "prompt_processed": slot.get("n_prompt_tokens_processed"),
            "prompt_cached": slot.get("n_prompt_tokens_cache"),
            "decoded_tokens": nxt.get("n_decoded"),
        }

    def _read_log_progress(self, task: Any) -> dict[str, Any]:
        path = self.server_log
        if not path.is_file() or task is None:
            return {}
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[-12000:]
        except OSError:
            return {}
        out: dict[str, Any] = {}
        for line in text.splitlines():
            task_match = TASK_LOG_RE.search(line)
            if not task_match or int(task_match.group(1)) != int(task):
                continue
            prefill = PREFILL_LOG_RE.search(line)
            if prefill:
                out["prompt_processed"] = int(prefill.group(1))
                out["prompt_progress"] = float(prefill.group(2))
                out["prefill_tok_s"] = float(prefill.group(4))
            prompt_eval = PROMPT_EVAL_RE.search(line)
            if prompt_eval:
                out["prompt_processed"] = int(prompt_eval.group(2))
                out["prompt_progress"] = 1.0
                out["prefill_tok_s"] = float(prompt_eval.group(3))
            decode = DECODE_LOG_RE.search(line)
            if decode:
                out["decoded_tokens"] = int(decode.group(1))
                out["decode_tok_s"] = float(decode.group(2))
        return out

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "load_error": self.load_error,
            "stack": EXAM,
            "config": str(CONFIG_PATH.relative_to(ROOT)),
            "gguf": self.cfg["gguf"],
            "server": "http://127.0.0.1:8080",
            "dashboard": f"http://127.0.0.1:{PORT}",
            "session": self.session.snapshot(),
            "metrics": self.metrics(),
        }


APP = Dashboard()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._json(200, APP.status())
            return
        if path == "/api/metrics":
            self._json(200, APP.metrics())
            return
        if path == "/api/events":
            self._sse()
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON"})
            return
        if path == "/api/chat":
            if not APP.ready:
                self._json(503, {"error": APP.load_error or "model is still loading"})
                return
            if APP.session.busy:
                self._json(409, {"error": "a turn is already running"})
                return
            text = str(payload.get("message") or "").strip()
            if not text:
                self._json(400, {"error": "message is empty"})
                return
            result = APP.session.ask(text, APP.bus)
            self._json(200 if result.get("ok") else 500, result)
            return
        if path == "/api/reset":
            if APP.session.busy:
                self._json(409, {"error": "wait for the current turn to finish"})
                return
            APP.session.reset()
            APP.bus.publish({"type": "session", "session": APP.session.snapshot()})
            self._json(200, {"ok": True, "session": APP.session.snapshot()})
            return
        self._json(404, {"error": "not found"})

    def _sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = APP.bus.subscribe()
        try:
            hello = json.dumps({"type": "status", "status": APP.status()})
            self.wfile.write(f"data: {hello}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    payload = q.get(timeout=15)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            APP.bus.unsubscribe(q)


def port_free(host: str, port: int) -> bool:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def main() -> None:
    if not HTML_PATH.is_file():
        raise SystemExit(f"Missing {HTML_PATH}")
    if not port_free("127.0.0.1", PORT) and HOST in ("0.0.0.0", "127.0.0.1"):
        raise SystemExit(f"Port {PORT} is already in use")
    APP.start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Live dashboard: http://127.0.0.1:{PORT}/", flush=True)
    print("Chat on that page. Port 8080 is the model server only.", flush=True)
    try:
        lan = subprocess.check_output(["hostname", "-I"], text=True).split()
        if lan:
            print(f"LAN:            http://{lan[0]}:{PORT}/", flush=True)
    except (OSError, subprocess.CalledProcessError):
        pass
    print("Loading Fine-tuned Q4 + filter + checker…", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard", flush=True)
    finally:
        APP._stop.set()
        if APP.server_proc and APP.server_proc.poll() is None:
            APP.server_proc.terminate()
        httpd.server_close()


if __name__ == "__main__":
    main()
