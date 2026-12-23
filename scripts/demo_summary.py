#!/usr/bin/env python3
"""Print viva demo banners: server/model info and post-run harness + device metrics."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import median

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]

_SYMBOL_RE = re.compile(r"symbol=['\"]([A-Z][A-Z0-9.]*)['\"]")
_TOOL_NAME_RE = re.compile(r"([a-z][a-z0-9_]*)\s*\(")


def _load_task(tasks_file: str, task_id: str) -> dict | None:
    if not tasks_file or not task_id:
        return None
    path = Path(tasks_file)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("id") == task_id:
                return row
    return None


def _task_scenario(task: dict) -> dict[str, str]:
    """Human-readable trading scenario for viva terminal output."""
    classes = ", ".join(task.get("involved_classes") or []) or "agent"
    turns_n = len(task.get("question") or [])
    tools: list[str] = []
    symbols: list[str] = []
    for turn_gt in task.get("ground_truth") or []:
        for call in turn_gt:
            text = str(call)
            tools.extend(_TOOL_NAME_RE.findall(text))
            symbols.extend(_SYMBOL_RE.findall(text))
    uniq_tools: list[str] = []
    for name in tools:
        if name not in uniq_tools:
            uniq_tools.append(name)
    uniq_sym: list[str] = []
    for sym in symbols:
        if sym not in uniq_sym:
            uniq_sym.append(sym)
    story = ""
    questions = task.get("question") or []
    if questions and questions[0]:
        first = questions[0][0] if questions[0] else {}
        story = str(first.get("content") or "").replace("\n", " ").strip()
        if len(story) > 72:
            story = story[:69] + "..."
    check = task.get("success_check") or {}
    check_s = ""
    if check.get("type") == "watchlist_contains":
        sym = check.get("symbol", "?")
        check_s = f"watchlist contains {sym}"
        if sym and sym not in uniq_sym:
            uniq_sym.append(str(sym))
    elif check:
        check_s = str(check.get("type") or "")
    return {
        "task_id": str(task.get("id") or ""),
        "backend": classes,
        "turns": str(turns_n),
        "tools": ", ".join(uniq_tools) if uniq_tools else "—",
        "stocks": ", ".join(uniq_sym) if uniq_sym else "—",
        "story": story or "—",
        "success_check": check_s or "—",
    }


def _print_scenario_banner(task: dict | None, *, title: str = "DEMO SCENARIO (TradingBot tool-calling)") -> None:
    if task is None:
        return
    s = _task_scenario(task)
    width = 62
    line = "═" * width
    thin = "─" * width

    def row(label: str, value: str) -> None:
        print(f"  {label:<14} {value}")

    print(line)
    print(f"  {title}")
    print(thin)
    row("Task", s["task_id"])
    row("Backend", s["backend"])
    row("User turns", s["turns"])
    row("Stocks", s["stocks"])
    row("Tools", s["tools"])
    row("Recall check", s["success_check"])
    row("Prompt", s["story"])
    print(line)
    print(flush=True)


def _gi_b(n: int | float | None) -> str:
    if n is None:
        return "—"
    return f"{float(n) / (1024**3):.2f} GiB"


def _kj(n: float | None) -> str:
    if n is None:
        return "—"
    return f"{n / 1000:.1f} kJ"


def _tok_s(tokens: float, ms: float) -> float | None:
    if ms <= 0 or tokens <= 0:
        return None
    return tokens * 1000.0 / ms


def cmd_server(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    client = cfg.get("client") or {}
    server = cfg.get("server") or {}
    gguf = Path(str(cfg.get("gguf") or ""))
    base = args.base_url.rstrip("/")
    ui = f"{base}/"

    props: dict | None = None
    try:
        r = requests.get(f"{base}/props", timeout=5)
        r.raise_for_status()
        props = r.json()
    except (requests.RequestException, ValueError):
        props = None

    model_file = gguf.name if gguf.name else "—"
    ftype = "—"
    n_ctx = cfg.get("context_size") or server.get("context_size") or "—"
    if props:
        mp = props.get("model_path") or ""
        if mp:
            model_file = Path(mp).name
        ftype = str(props.get("model_ftype") or props.get("model_type") or "—")
        settings = props.get("default_generation_settings") or {}
        if settings.get("n_ctx"):
            n_ctx = settings["n_ctx"]

    width = 62
    line = "═" * width
    thin = "─" * width

    def row(label: str, value: str) -> None:
        print(f"  {label:<14} {value}")

    lan = (getattr(args, "lan_url", None) or "").strip().rstrip("/")
    port = "8080"
    if "://" in ui:
        try:
            port = ui.rsplit(":", 1)[-1].rstrip("/")
        except IndexError:
            pass
    pi_ui = f"http://127.0.0.1:{port}/"
    remote = os.environ.get("A1_DEMO_REMOTE", "1") != "0"

    print(line)
    print("  LIVE DEMO — Web UI")
    if remote:
        print("  Headless/remote  Web UI is on the Pi only; watch live metrics in this terminal.")
        row("API / Web UI", f"{pi_ui}  (harness; optional llama-connect for remote browser)")
        if args.dashboard_uri:
            row("Dashboard", f"{args.dashboard_uri}  (export refreshes charts)")
    elif lan:
        row("Web UI (LAN)", f"{lan}/")
        row("Web UI (Pi)", pi_ui)
        if args.dashboard_uri:
            row("Dashboard", args.dashboard_uri)
    else:
        row("Web UI", ui)
        if args.dashboard_uri:
            row("Dashboard", args.dashboard_uri)
    print(thin)
    row("Config", str(cfg.get("name") or cfg_path.stem))
    row("Family", f"{cfg.get('model_family', '—')} {cfg.get('model_size', '')}".strip())
    row("GGUF", model_file)
    row("Format", str(ftype))
    row("Context", f"{n_ctx} tokens")
    row("Threads", str(server.get("threads") or "—"))
    row("Prompt cache", str(client.get("cache_prompt", False)))
    row("Thinking", str(client.get("enable_thinking", True)))
    tasks_file = getattr(args, "tasks_file", "") or ""
    task_id = getattr(args, "task_id", "") or ""
    _print_scenario_banner(_load_task(tasks_file, task_id))


def _config_key(cfg_path: Path, cfg: dict) -> tuple[str, str]:
    rel = str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path)
    improvement = str(cfg.get("improvement") or "").strip()
    if not improvement and "q8" in cfg_path.stem and "cache" in cfg_path.stem:
        improvement = "q8_prompt_cache"
    return rel, improvement


def _latest_dashboard_run(config_path: str, improvement: str) -> dict | None:
    dash = ROOT / "docs/data/dashboard.json"
    if not dash.is_file():
        return None
    with open(dash, encoding="utf-8") as handle:
        data = json.load(handle)
    runs = data.get("runs") or []
    matched: list[dict] = []
    for run in runs:
        stack = run.get("stack") or {}
        if config_path and stack.get("config_path") == config_path:
            matched.append(run)
        elif improvement and stack.get("improvement") == improvement:
            matched.append(run)
    return matched[-1] if matched else None


def cmd_reference(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    config_path, improvement = _config_key(cfg_path, cfg)
    run = _latest_dashboard_run(config_path, improvement)
    if not run:
        print("  (no cached dashboard metrics for this config yet — run export after harness)", flush=True)
        return

    width = 62
    line = "═" * width
    thin = "─" * width
    run_id = run.get("id") or "—"

    def row(label: str, value: str) -> None:
        print(f"  {label:<16} {value}")

    print(line)
    print("  REFERENCE METRICS (last dashboard export — not this live run)")
    row("Dashboard run", str(run_id))
    print(thin)

    char = run.get("characterization") or {}
    for meas in char.get("measurements") or []:
        approx = meas.get("requested_tokens_approx")
        if approx is None:
            continue
        pp = meas.get("prompt_per_second")
        pd = meas.get("predicted_per_second")
        row(
            f"Sweep ~{approx}",
            f"prefill {pp:.1f} tok/s, decode {pd:.2f} tok/s"
            if pp is not None and pd is not None
            else "—",
        )

    device = run.get("device") or {}
    if device:
        print(thin)
        row("Peak RSS", _gi_b(device.get("peak_memory_bytes")))
        tmax = device.get("temp_c_max")
        row("Temp max", f"{tmax:.1f} °C" if tmax is not None else "—")
        ej = device.get("energy_j")
        dur = device.get("duration_s")
        if ej is not None and dur and float(dur) > 0:
            row("Mean power", f"{float(ej) / float(dur):.2f} W (device trace)")

    sessions = run.get("sessions") or []
    if sessions:
        s0 = sessions[0]
        turns = s0.get("turns") or []
        if turns:
            t0 = turns[0]
            print(thin)
            row(
                "Held-out 1st call",
                f"wall {float(t0.get('wall_ms') or 0) / 1000:.0f} s"
                f" (prefill {float(t0.get('prefill_ms') or 0) / 1000:.0f} s)",
            )

    print(line)
    print(flush=True)


def _turn_rates(turns: list[dict]) -> tuple[list[float], list[float]]:
    prefill_rates: list[float] = []
    decode_rates: list[float] = []
    for turn in turns:
        pt = float(turn.get("prefill_ms") or 0)
        dt = float(turn.get("decode_ms") or 0)
        reproc = float(turn.get("tokens_reprocessed") or turn.get("prompt_tokens") or 0)
        comp = float(turn.get("completion_tokens") or 0)
        p_rate = _tok_s(reproc, pt)
        d_rate = _tok_s(comp, dt)
        if p_rate is not None:
            prefill_rates.append(p_rate)
        if d_rate is not None:
            decode_rates.append(d_rate)
    return prefill_rates, decode_rates


def cmd_results(args: argparse.Namespace) -> None:
    run_dir = Path(args.history_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    session_path = run_dir / "demo_live" / f"{args.task_id}.json"
    device_path = run_dir / "device.json"

    if not session_path.is_file():
        print(f"  (no session log at {session_path})", file=sys.stderr)
        return

    with open(session_path, encoding="utf-8") as handle:
        session = json.load(handle)

    device: dict | None = None
    if device_path.is_file():
        with open(device_path, encoding="utf-8") as handle:
            device = json.load(handle)

    turns = session.get("turns") or []
    prefill_rates, decode_rates = _turn_rates(turns)
    med_p = median(prefill_rates) if prefill_rates else None
    med_d = median(decode_rates) if decode_rates else None

    wall_ms = session.get("session_wall_ms")
    if wall_ms is None and turns:
        wall_ms = sum(float(t.get("wall_ms") or 0) for t in turns)
    wall_s = float(wall_ms or 0) / 1000.0

    ok_calls = sum(
        1 for t in turns for v in (t.get("call_validity") or []) if v.get("ok")
    )
    total_calls = sum(len(t.get("call_validity") or []) for t in turns)

    width = 62
    line = "═" * width
    thin = "─" * width

    def row(label: str, value: str) -> None:
        print(f"  {label:<16} {value}")

    task_path = getattr(args, "tasks_file", "") or ""
    _print_scenario_banner(
        _load_task(task_path, args.task_id),
        title="DEMO RUN METRICS (this harness session)",
    )
    task = _load_task(task_path, args.task_id)
    has_recall = bool((task or {}).get("success_check"))

    print(line)
    print("  SESSION METRICS")
    print(thin)
    if total_calls:
        tool_label = f"{ok_calls}/{total_calls}"
        if ok_calls == total_calls:
            tool_label += " PASS"
        row("Tool calls valid", tool_label)
    else:
        row("Tool calls valid", "—")
    if has_recall:
        recall = session.get("success")
        if recall is True:
            row("Recall check", "PASS")
        elif recall is False:
            row("Recall check", "FAIL")
        else:
            row("Recall check", "—")
    err = session.get("error")
    if err:
        err_s = str(err).replace("\n", " ")
        if len(err_s) > 72:
            err_s = err_s[:69] + "..."
        row("Session error", err_s)
    row("Session wall", f"{wall_s / 60:.1f} min ({wall_s:.0f} s)" if wall_s else "—")
    if med_p is not None:
        row("Prefill (med.)", f"{med_p:.1f} tok/s")
    else:
        row("Prefill (med.)", "—")
    if med_d is not None:
        row("Decode (med.)", f"{med_d:.2f} tok/s")
    else:
        row("Decode (med.)", "—")

    if turns:
        first = turns[0]
        row(
            "1st call latency",
            f"prefill {float(first.get('prefill_ms') or 0) / 1000:.1f} s"
            f" + decode {float(first.get('decode_ms') or 0) / 1000:.1f} s"
            f" = wall {float(first.get('wall_ms') or 0) / 1000:.1f} s",
        )

    if device:
        print(thin)
        row("Energy", _kj(device.get("energy_j")))
        row("Peak RSS", _gi_b(device.get("peak_memory_bytes")))
        tmax = device.get("temp_c_max")
        row("Temp max", f"{tmax:.1f} °C" if tmax is not None else "—")
        dur = device.get("duration_s")
        ej = device.get("energy_j")
        if dur and ej and float(dur) > 0:
            row("Mean power", f"{float(ej) / float(dur):.2f} W (avg over trace)")
        throttle = device.get("throttled_during") or []
        row("Throttled", ", ".join(throttle) if throttle else "none during run")

    scores = session.get("scores") or {}
    if scores.get("scored"):
        row(
            "BFCL turns",
            f"{scores.get('turns_ok')}/{scores.get('turns_total')}",
        )

    print(line)
    print(flush=True)


_DECODE_RE = re.compile(r"n_gen\s*=\s*(\d+).*?\btg\s*=\s*([0-9.]+)\s*t/s")
_PROMPT_PROC_RE = re.compile(
    r"prompt processing, n_tokens\s*=\s*\d+.*?([\d.]+)\s*tokens per second"
)
_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens"
    r".*?([\d.]+)\s*tokens per second"
)
_EVAL_DONE_RE = re.compile(
    r"eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second"
)
_HARNESS_TURN_RE = re.compile(r"^\s*turn\s+(\d+):", re.MULTILINE)
_HARNESS_FINISH_RE = re.compile(
    r"success=(?P<success>\S+)\s+.*calls=(?P<ok>\d+)/(?P<total>\d+)"
    r"(?:\s+error=(?P<error>.+))?"
)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_wrap_pid(pid_file: Path) -> int | None:
    if not pid_file.is_file():
        return None
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _load_trace_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _energy_j_so_far(samples: list[dict]) -> float | None:
    if len(samples) < 2:
        return None
    total = 0.0
    have = False
    for prev, curr in zip(samples, samples[1:]):
        p0 = prev.get("power_w")
        p1 = curr.get("power_w")
        dt = float(curr.get("t_s", 0)) - float(prev.get("t_s", 0))
        if dt <= 0 or p0 is None or p1 is None:
            continue
        total += 0.5 * (float(p0) + float(p1)) * dt
        have = True
    return total if have else None


def _tail_server_metrics(log_path: Path) -> dict[str, object]:
    """Snapshot from llama-server.log (prefill in-flight, last prefill/decode, live decode)."""
    empty: dict[str, object] = {
        "prefill_tps": None,
        "prefill_mode": None,
        "prefill_tokens": None,
        "decode_live_tps": None,
        "decode_live_n": None,
        "decode_done_tps": None,
        "decode_done_tokens": None,
    }
    if not log_path.is_file():
        return empty
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as handle:
            handle.seek(max(0, size - 131072))
            chunk = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return empty

    snap = dict(empty)
    for line in chunk.splitlines():
        if "print_timing" not in line:
            continue
        m = _PROMPT_PROC_RE.search(line)
        if m:
            snap["prefill_tps"] = float(m.group(1))
            snap["prefill_mode"] = "processing"
            continue
        m = _PROMPT_EVAL_RE.search(line)
        if m:
            snap["prefill_tps"] = float(m.group(2))
            snap["prefill_tokens"] = int(m.group(1))
            snap["prefill_mode"] = "last_req"
            continue
        m = _EVAL_DONE_RE.search(line)
        if m:
            snap["decode_done_tps"] = float(m.group(2))
            snap["decode_done_tokens"] = int(m.group(1))
            continue
        m = _DECODE_RE.search(line)
        if m:
            snap["decode_live_tps"] = float(m.group(2))
            snap["decode_live_n"] = int(m.group(1))
    return snap


def _format_tps(label: str, tps: float | None, extra: str = "") -> str:
    if tps is None:
        return f"{label} —"
    suffix = f" {extra}".rstrip()
    return f"{label} {tps:.2f} tok/s{suffix}"


def _live_session_turn_rates(run_dir: Path | None, task_id: str) -> tuple[float | None, float | None, int]:
    """Medians from archived session if harness finished writing demo_live JSON."""
    if run_dir is None or not task_id:
        return None, None, 0
    path = run_dir / "demo_live" / f"{task_id}.json"
    if not path.is_file():
        return None, None, 0
    try:
        with open(path, encoding="utf-8") as handle:
            session = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None, None, 0
    turns = session.get("turns") or []
    prefill_rates, decode_rates = _turn_rates(turns)
    med_p = median(prefill_rates) if prefill_rates else None
    med_d = median(decode_rates) if decode_rates else None
    return med_p, med_d, len(turns)


def _read_harness_log(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _harness_log_slice(log_text: str, task_id: str) -> str:
    """Only the current run — appended viva logs must not reuse old success= lines."""
    if not log_text.strip():
        return ""
    markers: list[int] = []
    if task_id:
        needle = f"running {task_id}"
        idx = log_text.rfind(needle)
        if idx >= 0:
            markers.append(idx)
    banner = "======== viva demo"
    bidx = log_text.rfind(banner)
    if bidx >= 0:
        markers.append(bidx)
    if not markers:
        return log_text
    return log_text[max(markers) :]


def _format_tool_calls_outcome(ok: int, total: int, *, error: str | None) -> str:
    if total <= 0:
        return "tool calls — (none yet)"
    label = f"tool calls {ok}/{total}"
    if ok == total:
        label += " PASS"
    if error and error not in ("None", "null", ""):
        short = error.replace("\n", " ")
        if len(short) > 48:
            short = short[:45] + "..."
        return f"{label} (session error after tool step: {short})"
    return label


def _parse_harness_finish_line(line: str) -> str | None:
    match = _HARNESS_FINISH_RE.search(line)
    if not match:
        return None
    ok = int(match.group("ok"))
    total = int(match.group("total"))
    err_raw = (match.group("error") or "").strip()
    error = None if err_raw in ("None", "") else err_raw
    outcome = _format_tool_calls_outcome(ok, total, error=error)
    return f"stage finished — {outcome}"


def _harness_stage(log_text: str, task_id: str, sm: dict[str, object]) -> str:
    """Stage line: turn, tools, stocks in reply — matches harness tee output."""
    log_text = _harness_log_slice(log_text, task_id)
    if not log_text.strip():
        return "stage waiting — harness log empty"
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if "success=" in stripped and "calls=" in stripped:
            finished = _parse_harness_finish_line(stripped)
            if finished:
                return finished
            return f"stage finished — {stripped[:58]}"
    last_turn_line = ""
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("turn ") and (
            "tool_calls=" in stripped or "no tool_calls" in stripped
        ):
            last_turn_line = stripped
            break
    if last_turn_line:
        base = last_turn_line[:78]
        if sm.get("prefill_mode") == "processing":
            return f"{base} | LLM prefill"
        if sm.get("decode_live_tps") is not None:
            return f"{base} | LLM decode"
        return base
    if task_id and f"running {task_id}" in log_text:
        label = task_id
        if sm.get("prefill_mode") == "processing":
            return f"stage harness — {label} (TradingBot tools) | LLM prefill"
        return f"stage harness — {label} (loading prompt + tool schemas)"
    if "recording harness" in log_text:
        return "stage setup — device trace, then TradingBot harness"
    if "harness:" in log_text:
        return "stage harness — starting"
    return "stage waiting — harness"


def cmd_live(args: argparse.Namespace) -> None:
    interval = max(1.0, float(args.interval))
    pid_file = Path(args.pid_file)
    marker = Path(args.marker)
    server_log = Path(args.server_log)
    harness_log = Path(args.harness_log)
    if not pid_file.is_absolute():
        pid_file = ROOT / pid_file
    if not marker.is_absolute():
        marker = ROOT / marker
    if not server_log.is_absolute():
        server_log = ROOT / server_log
    if not harness_log.is_absolute():
        harness_log = ROOT / harness_log

    task_id = (getattr(args, "task_id", None) or "").strip()
    tasks_file = (getattr(args, "tasks_file", None) or "").strip()
    task = _load_task(tasks_file, task_id)
    _print_scenario_banner(task, title="LIVE RUN — scenario (stocks / tools / turns)")
    print(
        f"==> Metrics every {interval:.0f}s — stage, prefill/decode tok/s, power",
        flush=True,
    )
    t0 = time.monotonic()
    last_line = ""
    while True:
        pid = _read_wrap_pid(pid_file)
        if pid is None:
            if time.monotonic() - t0 > 120:
                print("  (waiting for harness wrapper pid…)", flush=True)
            time.sleep(min(interval, 1.0))
            continue
        if not _pid_alive(pid):
            break

        elapsed = time.monotonic() - t0
        run_dir: Path | None = None
        if marker.is_file():
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
                run_dir = Path(payload["run_dir"])
            except (OSError, json.JSONDecodeError, KeyError):
                run_dir = None

        parts = [f"[live +{elapsed:.0f}s]"]
        power_s = temp_s = rss_s = energy_s = throttle_s = "—"
        if run_dir is not None:
            rows = _load_trace_rows(run_dir / "device_trace.jsonl")
            if rows:
                last = rows[-1]
                pw = last.get("power_w")
                tc = last.get("temp_c")
                rb = last.get("rss_bytes")
                if pw is not None:
                    power_s = f"{float(pw):.2f} W"
                if tc is not None:
                    temp_s = f"{float(tc):.1f} °C"
                if rb is not None:
                    rss_s = _gi_b(rb)
                ej = _energy_j_so_far(rows)
                if ej is not None:
                    energy_s = _kj(ej)
                thr = last.get("throttled_now") or []
                if thr:
                    throttle_s = ",".join(str(x) for x in thr)

        sm = _tail_server_metrics(server_log)
        prefill_extra = ""
        if sm.get("prefill_mode") == "processing":
            prefill_extra = "(prompt processing)"
        elif sm.get("prefill_mode") == "last_req" and sm.get("prefill_tokens"):
            prefill_extra = f"(last req {sm['prefill_tokens']} prompt tok)"
        prefill_s = _format_tps("prefill", sm.get("prefill_tps"), prefill_extra)  # type: ignore[arg-type]

        if sm.get("decode_live_tps") is not None:
            decode_s = _format_tps(
                "decode",
                sm.get("decode_live_tps"),  # type: ignore[arg-type]
                f"(gen n={sm.get('decode_live_n')})",
            )
        elif sm.get("decode_done_tps") is not None:
            decode_s = _format_tps(
                "decode",
                sm.get("decode_done_tps"),  # type: ignore[arg-type]
                f"(last {sm.get('decode_done_tokens')} tok)",
            )
        else:
            decode_s = "decode —"

        med_p, med_d, n_turns = _live_session_turn_rates(run_dir, task_id)
        harness_rates = ""
        if n_turns and (med_p is not None or med_d is not None):
            p_txt = f"{med_p:.1f}" if med_p is not None else "—"
            d_txt = f"{med_d:.2f}" if med_d is not None else "—"
            harness_rates = f"  |  harness_med prefill {p_txt} decode {d_txt} tok/s ({n_turns} steps)"

        log_text = _read_harness_log(harness_log)
        stage = _harness_stage(log_text, task_id, sm)

        line = (
            f"{parts[0]}  {prefill_s}  {decode_s}  "
            f"power {power_s}  temp {temp_s}  RSS {rss_s}  energy {energy_s}"
            f"{f'  throttle {throttle_s}' if throttle_s != '—' else ''}"
            f"  |  {stage}{harness_rates}"
        )
        if line != last_line or int(elapsed) % 30 == 0:
            print(line, flush=True)
            last_line = line

        time.sleep(interval)

    print("==> Live metrics stopped (harness finished).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("server", help="model + live UI after server is up")
    srv.add_argument("--config", required=True)
    srv.add_argument("--base-url", default="http://127.0.0.1:8080")
    srv.add_argument(
        "--dashboard-uri",
        default="",
        help="file:// or https URL to docs/index.html for metrics charts",
    )
    srv.add_argument(
        "--lan-url",
        default="",
        help="http://pi-lan-ip:port/ for browsers on your laptop (Pi Connect remote shell)",
    )
    srv.add_argument("--task-id", default="")
    srv.add_argument("--tasks-file", default="")
    srv.set_defaults(func=cmd_server)

    res = sub.add_parser("results", help="tok/s, latency, power from archived run")
    res.add_argument("--history-dir", required=True, help="e.g. results/baseline/history/<id>")
    res.add_argument("--task-id", required=True)
    res.add_argument("--tasks-file", default="")
    res.set_defaults(func=cmd_results)

    ref = sub.add_parser(
        "reference",
        help="tok/s and device from docs/data/dashboard.json (while harness runs)",
    )
    ref.add_argument("--config", required=True)
    ref.set_defaults(func=cmd_reference)

    live = sub.add_parser("live", help="print harness metrics every N seconds")
    live.add_argument("--interval", type=float, default=5.0)
    live.add_argument("--pid-file", required=True)
    live.add_argument("--marker", required=True)
    live.add_argument("--server-log", required=True)
    live.add_argument("--harness-log", required=True)
    live.add_argument("--task-id", default="")
    live.add_argument("--tasks-file", default="")
    live.set_defaults(func=cmd_live)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()