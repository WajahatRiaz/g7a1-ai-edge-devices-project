"""Let the model try each generated request on its own and keep the attempts that are fully right.

Every request starts from the reference history. The prompt rules are on and the checker is off.
A failed request is tried again with another seed. The server runs many requests at once, so these
runs are for training data only, not for timing.
"""

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import run_local_tasks as local
from managed_server import local_server
from run_harness import ROOT, load_jsonl, make_harness

LOOKUPS = {"get_symbol_by_name", "get_user_id", "get_order_history", "get_stock_info"}


def clean(result, turn):
    """Right by BFCL's rules, with a written answer and at most one lookup nobody asked for."""
    if result.error or not (result.scores or {}).get("scored"):
        return False
    row = result.scores["turns"][turn]
    extra = [c.split("{")[0] for c in row["call_match"]["extra_calls"]]
    return bool(row["ok"] and len(extra) <= 1 and set(extra) <= LOOKUPS
                and (result.messages[-1].get("content") or "").strip() and not result.messages[-1].get("tool_calls"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=ROOT / "data/tasks/finetune.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "results/finetune/turns")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--slot-context", type=int, default=9216)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Conversations, for a smoke test")
    parser.add_argument("--kinds", nargs="+", help="Only these kinds of request, to top up the weak ones")
    parser.add_argument("--minutes", type=float, default=60, help="Start no new request after this long")
    parser.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"),
                        help="Share the work between servers, because sampling is limited by one CPU thread per server")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = local.config_for("free_long_filter", 8151 + args.shard[0])
    size = args.slots * args.slot_context
    cfg.update(name="collect", context_size=size, context_size_max=size)
    cfg["server"]["parallel"] = args.slots
    cfg["client"].update(rules=True, max_tokens=800)  # long rambles are no use as examples
    config = args.out / f"config_{args.shard[0]}.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    tasks = load_jsonl(args.tasks)[:args.limit]
    tools = make_harness(cfg)._tools_for_task(["MessageAPI", "TradingBot"])
    (args.out / "tools.json").write_text(json.dumps(tools), encoding="utf-8")

    def run(job):
        task, turn = job
        path = args.out / f"{task['id']}_{turn}.json"
        before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"attempts": 0, "messages": None}
        if before["messages"] or before["attempts"] >= args.attempts or time.time() > stop:
            return
        kept = None
        for attempt in range(before["attempts"] + 1, args.attempts + 1):
            harness = make_harness(cfg, seed=attempt)
            harness.max_tool_iters = 6
            result = harness.run_task(task, teacher_forced=True, only_turn=turn)
            if clean(result, turn):
                kept = result.messages
                break
        path.write_text(json.dumps({"task_id": task["id"], "turn": turn, "kind": task["kinds"][turn],
                                    "attempts": attempt, "messages": kept}), encoding="utf-8")

    jobs = [(t, i) for t in tasks for i in range(len(t["question"]))
            if not args.kinds or t["kinds"][i] in args.kinds]
    random.Random(1).shuffle(jobs)
    jobs = jobs[args.shard[0]::args.shard[1]]
    stop = time.time() + 60 * args.minutes
    with local_server(config, cfg, make_harness(cfg).client, args.out / f"server_{args.shard[0]}.log"):
        with ThreadPoolExecutor(args.slots) as pool:
            list(pool.map(run, jobs))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in args.out.glob("finetune_*.json")]
    seen, first, kept = Counter(), Counter(), Counter()
    for row in rows:
        seen[row["kind"]] += 1
        first[row["kind"]] += bool(row["messages"]) and row["attempts"] == 1
        kept[row["kind"]] += bool(row["messages"])
    report = {k: {"requests": n, "right_first_time": first[k], "kept": kept[k]} for k, n in seen.most_common()}
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"kept {sum(kept.values())} of {len(rows)}; right first time {sum(first.values())}")
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
