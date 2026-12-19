#!/usr/bin/env python3
"""Run the agent harness on a task JSONL split against llama-server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(
    0,
    str(ROOT / "third_party" / "gorilla" / "berkeley-function-call-leaderboard"),
)

from a1_agent.client import LlamaServerClient
from a1_agent.harness import AgentHarness, write_session_log


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "baseline.yaml"))
    parser.add_argument(
        "--split",
        choices=["train", "test", "long_extra", "demo_live"],
        default="test",
    )
    parser.add_argument(
        "--tasks-file",
        default=None,
        help="JSONL task list (overrides --split path from config)",
    )
    parser.add_argument("--task-id", default=None, help="Run a single task id")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--long-context",
        dest="long_context",
        action="store_true",
        default=False,
        help=(
            "Use BFCL long-context backend dumps (huge TradingBot history). "
            "Off by default — can OOM the Pi with BF16 + very large -c."
        ),
    )
    parser.add_argument(
        "--no-long-context",
        dest="long_context",
        action="store_false",
        help="Disable verbose long-context tool dumps (default; safer on the Pi)",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["tool_subset"], encoding="utf-8") as f:
        subset = json.load(f)

    if args.tasks_file:
        tasks_path = Path(args.tasks_file)
        if not tasks_path.is_absolute():
            tasks_path = ROOT / tasks_path
    else:
        tasks_path = ROOT / cfg["tasks"][args.split]
    tasks = load_jsonl(tasks_path)
    if args.task_id:
        tasks = [t for t in tasks if t["id"] == args.task_id]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit(f"No tasks selected from {tasks_path}")

    host = cfg["server"]["host"]
    port = cfg["server"]["port"]
    base_url = args.base_url or f"http://{host}:{port}"
    client_cfg = cfg["client"]
    enable_thinking = bool(client_cfg.get("enable_thinking", True))
    timeout_s = float(
        os.environ.get("A1_CLIENT_TIMEOUT_S", client_cfg.get("timeout_s", 1800.0))
    )
    client = LlamaServerClient(
        base_url=base_url,
        cache_prompt=bool(client_cfg["cache_prompt"]),
        temperature=float(client_cfg["temperature"]),
        top_p=float(client_cfg["top_p"]),
        top_k=int(client_cfg.get("top_k", 20)),
        max_tokens=int(client_cfg["max_tokens"]),
        timeout_s=timeout_s,
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    if not client.health():
        raise SystemExit(
            f"llama-server not healthy at {base_url}. Start it first "
            "(see README Commands)."
        )

    harness = AgentHarness(
        client,
        subset["backends"],
        long_context=bool(args.long_context),
        put_schemas_in_system=bool(client_cfg["schemas_in_system_prompt"]),
        pass_tools_api=bool(client_cfg.get("pass_tools_api", True)),
        tool_choice=client_cfg.get("tool_choice", "auto"),
    )
    print(
        f"harness: long_context={args.long_context} "
        f"pass_tools_api={client_cfg.get('pass_tools_api', True)} "
        f"enable_thinking={enable_thinking} "
        f"temperature={client_cfg['temperature']} top_p={client_cfg['top_p']} "
        f"top_k={client_cfg.get('top_k', 20)}",
        flush=True,
    )

    metrics_root = (
        Path(os.environ["A1_RESULTS_DIR"])
        if os.environ.get("A1_RESULTS_DIR")
        else ROOT / cfg["metrics_dir"]
    )
    out_dir = metrics_root / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for task in tasks:
        print(f"running {task['id']} ...", flush=True)
        result = harness.run_task(task)
        write_session_log(result, out_dir / f"{task['id']}.json")
        ok_calls = sum(
            1
            for turn in result.turns
            for v in turn.call_validity
            if v.get("ok")
        )
        total_calls = sum(len(turn.call_validity) for turn in result.turns)
        scores = result.scores or {}
        per_turn = (
            f"{scores['turns_ok']}/{scores['turns_total']}"
            if scores.get("scored")
            else None
        )
        summary.append(
            {
                "task_id": result.task_id,
                "success": result.success,
                "error": result.error,
                "n_turns": len(result.turns),
                "call_validity": f"{ok_calls}/{total_calls}",
                "per_turn_accuracy": per_turn,
                "first_failed_turn": scores.get("first_failed_turn"),
            }
        )
        print(
            f"  success={result.success} turns_ok={per_turn} "
            f"calls={ok_calls}/{total_calls} error={result.error}",
            flush=True,
        )

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {summary_path}")
    # A task the model gets wrong is a measurement, not a crash. Only fail the
    # script (and stop wrapper chains) when a session raised an error.
    if any(row.get("error") for row in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
