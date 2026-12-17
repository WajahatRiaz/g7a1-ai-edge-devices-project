#!/usr/bin/env python3
"""Score saved session logs against BFCL ground truth, offline.

Works on the per-task JSON files run_harness.py writes (for example
results/baseline/test/*.json). It needs no llama-server and no Pi, so it can run on a
laptop. Logs written before the harness recorded `tool_calls` cannot be
scored, because the call arguments were not saved; they are listed as such.

Examples:
  python scripts/score_sessions.py results/baseline/test
  python scripts/score_sessions.py results/baseline/test/multi_turn_long_context_118.json \
      --out results/baseline/test/accuracy.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# setup.sh puts these on the path through a .pth file; adding them here too
# lets the script run from any Python that has the gorilla submodule checked out.
for _path in (
    ROOT / "src",
    ROOT / "third_party/gorilla/berkeley-function-call-leaderboard",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from a1_agent.scoring import decode_turns, score_isolated_turns, score_session  # noqa: E402


def load_tasks(paths: list[Path]) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    task = json.loads(line)
                    tasks[task["id"]] = task
    return tasks


def session_files(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files.extend(
                p for p in sorted(item.glob("*.json")) if p.name != "summary.json"
            )
        else:
            files.append(item)
    return files


def _fmt(rate: float | None) -> str:
    return "  -" if rate is None else f"{rate:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="session JSON files or dirs")
    parser.add_argument(
        "--tasks",
        nargs="+",
        type=Path,
        default=[ROOT / "data/tasks/test.jsonl", ROOT / "data/tasks/train.jsonl"],
        help="task JSONL files holding ground truth",
    )
    parser.add_argument(
        "--long-context",
        choices=["auto", "on", "off"],
        default="auto",
        help="backend mode to replay in; auto uses the value saved in the log",
    )
    parser.add_argument("--out", type=Path, help="write the full results as JSON")
    args = parser.parse_args()

    tasks = load_tasks([p for p in args.tasks if p.exists()])
    rows = []
    for path in session_files(args.inputs):
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            rows.append({"file": str(path), "task_id": None, "status": f"unreadable: {exc}"})
            continue
        task_id = payload.get("task_id")
        task = tasks.get(task_id)
        row = {"file": str(path), "task_id": task_id}
        turns = payload.get("turns") or []
        if task is None:
            row["status"] = "unknown task"
        elif not task.get("ground_truth"):
            row["status"] = "no ground truth (custom success_check only)"
            row["success"] = payload.get("success")
        elif payload.get("error"):
            # The session stopped early; missing turns are not model mistakes.
            row["status"] = f"not scored: session error: {payload['error']}"
        elif not turns:
            row["status"] = "not scorable: no turns logged"
        elif any("tool_calls" not in t for t in turns):
            row["status"] = "not scorable: log has no tool_calls (old harness)"
        else:
            if args.long_context == "auto":
                saved = payload.get("long_context")
                long_context = bool(saved) if saved is not None else False
            else:
                long_context = args.long_context == "on"
            try:
                decoded = decode_turns(turns, len(task["question"]))
                scorer = score_isolated_turns if payload.get("teacher_forced") else score_session
                scores = scorer(task, decoded, long_context=long_context)
                row.update(status="scored", scores=scores)
                if task.get("success_check") and not payload.get("teacher_forced"):
                    # The task's own check (e.g. early_detail_used) was run
                    # live by the harness; it needs backend state, so it is
                    # read from the log, not recomputed here.
                    row["custom_success"] = payload.get("success")
                    row["success_check_detail"] = payload.get("success_check_detail")
            except Exception as exc:  # noqa: BLE001 - one bad log must not stop the rest
                row["status"] = f"scoring error: {exc}"
        rows.append(row)

    scored = [r for r in rows if r["status"] == "scored"]
    print(
        f"{'task':40s} {'success':8s} {'turns ok':9s} {'first fail':10s} "
        f"names  args  own check"
    )
    for row in rows:
        if row["status"] != "scored":
            print(f"{str(row['task_id']):40s} {row['status']}")
            continue
        s = row["scores"]
        rates = s["call_match_rates"]
        print(
            f"{row['task_id']:40s} {str(s['session_success']):8s} "
            f"{s['turns_ok']}/{s['turns_total']:<7} {str(s['first_failed_turn']):10s} "
            f"{_fmt(rates['names_exact'])}   {_fmt(rates['args_exact'])}  "
            f"{'-' if 'custom_success' not in row else row['custom_success']}"
        )
    if scored:
        sessions = [r for r in scored if r["scores"]["session_success"] is not None]
        n_success = sum(1 for r in sessions if r["scores"]["session_success"])
        turns_ok = sum(r["scores"]["turns_ok"] for r in scored)
        turns_total = sum(r["scores"]["turns_total"] for r in scored)
        share = f" ({turns_ok / turns_total:.1%})" if turns_total else ""
        own = [r for r in scored if "custom_success" in r]
        if own:
            print(
                "own checks (early_detail_used etc.): "
                f"{sum(1 for r in own if r['custom_success'])}/{len(own)} passed; "
                "'success' above is BFCL's state-based score"
            )
        if sessions:
            print(f"\nSuccessful sessions {n_success}/{len(sessions)}")
        print(f"Correct turns {turns_ok}/{turns_total}{share}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, default=str)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
