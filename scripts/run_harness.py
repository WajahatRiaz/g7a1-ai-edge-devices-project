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
from a1_agent.context import OutputPolicy
from a1_agent.harness import AgentHarness, write_session_log


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_harness(
    cfg: dict, *, seed: int | None = None, base_url: str | None = None,
    long_context: bool | None = None, policy: str | None = None, budget: int | None = None,
) -> AgentHarness:
    with open(ROOT / cfg["tool_subset"], encoding="utf-8") as f:
        subset = json.load(f)
    server = cfg["server"]
    settings = cfg["client"]
    client = LlamaServerClient(
        base_url=base_url or f"http://{server['host']}:{server['port']}",
        cache_prompt=bool(settings["cache_prompt"]),
        temperature=float(settings["temperature"]),
        top_p=float(settings["top_p"]),
        top_k=int(settings.get("top_k", 20)),
        max_tokens=int(settings["max_tokens"]),
        timeout_s=float(os.environ.get("A1_CLIENT_TIMEOUT_S", settings.get("timeout_s", 1800))),
        chat_template_kwargs={"enable_thinking": settings.get("enable_thinking", True)},
        seed=seed if seed is not None else settings.get("seed"),
    )
    return AgentHarness(
        client, subset["backends"],
        long_context=settings.get("long_context", False) if long_context is None else long_context,
        put_schemas_in_system=bool(settings["schemas_in_system_prompt"]),
        pass_tools_api=bool(settings.get("pass_tools_api", True)),
        tool_choice=settings.get("tool_choice", "auto"),
        **{key: bool(settings.get(key, False)) for key in ("rules", "checker", "nudge")},
        policy=OutputPolicy(
            policy or settings.get("context_policy", "legacy"),
            budget if budget is not None else settings.get("output_budget", 12000),
        ),
    )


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
    parser.add_argument("--seed", type=int)
    parser.add_argument("--check-template", action="store_true",
                        help="Compare rendered prompts with /apply-template during diagnostic runs")
    parser.add_argument("--out-dir", type=Path, help="Results root for this run")
    parser.add_argument("--teacher-forced", action="store_true",
                        help="Evaluate each turn after replaying its reference prefix")
    parser.add_argument("--context-policy", choices=["legacy", "full", "filter"])
    parser.add_argument("--output-budget", type=int, help="Characters per tool output")
    parser.add_argument(
        "--long-context",
        action=argparse.BooleanOptionalAction, default=None,
        help="Override client.long_context in the experiment YAML",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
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

    if args.teacher_forced and any(not t.get("ground_truth") for t in tasks):
        parser.error("--teacher-forced requires ground truth for every selected task")
    harness = make_harness(
        cfg, seed=args.seed, base_url=args.base_url, long_context=args.long_context,
        policy=args.context_policy, budget=args.output_budget,
    )
    harness.client.check_template = args.check_template
    if not harness.client.health():
        raise SystemExit(f"Start llama-server at {harness.client.base_url} first")
    print(f"long_context={harness.long_context} seed={harness.client.seed} policy={harness.policy}")

    metrics_root = (
        Path(os.environ["A1_RESULTS_DIR"])
        if os.environ.get("A1_RESULTS_DIR")
        else ROOT / cfg["metrics_dir"]
    )
    if args.out_dir:
        metrics_root = args.out_dir
    elif not os.environ.get("A1_RESULTS_DIR") and (args.seed is not None or args.teacher_forced
                                                   or args.context_policy or args.output_budget):
        mode = "isolated" if args.teacher_forced else "free"
        length = "long" if harness.long_context else "short"
        metrics_root /= cfg["name"]
        metrics_root /= f"{mode}-{length}-{harness.policy.name}-{harness.policy.budget}-seed-{harness.client.seed}"
    out_dir = metrics_root / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for task in tasks:
        print(f"running {task['id']} ...", flush=True)
        result = harness.run_task(task, teacher_forced=args.teacher_forced)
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
                "n_turns": len({turn.turn_index for turn in result.turns}),
                "n_requests": len(result.turns),
                "seed": result.seed,
                "teacher_forced": result.teacher_forced,
                "final_prompt_tokens": result.turns[-1].prompt_tokens if result.turns else None,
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
