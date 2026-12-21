"""Run matched A1 configurations on a host or Pi, one server at a time."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from agent_cli import demo_task
from derive_experiment_config import deep_set
from managed_server import buffer_sizes, local_server
from run_harness import ROOT, load_jsonl, make_harness
from sample_device import platform_name
from stack_snapshot import provenance, snapshot_stack


def course_recipes(recipes):
    """Keep BFCL long mode and unconstrained sampling throughout the A1 chain."""
    result = {
        "a1_baseline": {
            "client.long_context": True, "client.context_policy": "legacy",
            "client.pass_tools_api": False, "client.unconstrained_sampling": True,
        },
        "a1_cache": {"parent": "a1_baseline", "client.cache_prompt": True},
    }
    for weight in ("q8", "q4", "plain", "own", "generic", "mixed_a", "mixed_b", "mixed_c"):
        name = "a1_" + weight
        result[name] = {**recipes[weight], "parent": "a1_" + recipes[weight]["parent"]}
        result[name + "_32k"] = {
            "parent": name, "context_size": 32768, "context_size_max": 32768,
        }
        result[name + "_full"] = {
            "parent": name + "_32k", "client.context_policy": "full",
            "server.cache_type_k": "f16", "server.cache_type_v": "f16",
        }
        result[name + "_kv"] = {**recipes["long_q8"], "parent": name + "_full"}
        result[name + "_filter"] = {**recipes["filter"], "parent": name + "_kv"}
    # Pruned GGUFs use Q8. Keep their control at the same precision.
    for variant in ("drop2", "drop3", "drop4"):
        result["a1_" + variant] = {**recipes[variant], "parent": "a1_q8_filter"}
    result["a1_recovered"] = {**recipes["recovered"], "parent": "a1_drop2"}
    return result


def resolve_stack(name, recipes):
    cfg = yaml.safe_load((ROOT / "configs/baseline.yaml").read_text(encoding="utf-8"))
    chain = []
    current = name
    while current:
        if current in chain or current not in recipes:
            raise ValueError(f"Invalid experiment parent: {current}")
        chain.append(current)
        current = recipes[current].get("parent")
    for item in reversed(chain):
        for key, value in recipes[item].items():
            if key != "parent":
                deep_set(cfg, key, value)
    cfg["name"] = name
    cfg["parent_baseline"] = recipes[name].get("parent")
    cfg["server"].setdefault("threads_batch", 4)
    cfg["dashboard"]["milestone_week"] = 3
    cfg["pi_scenarios"]["export"]["git_push"] = False
    return cfg


def startup_times(harness, ready_ms):
    """Same first request and fresh simulated account for both probes."""
    task = demo_task([[{"role": "user", "content": "Call get_account_info to show my balance."}]])
    timings = {"server_ready_ms": ready_ms}
    harness.max_tool_iters = 1
    for label in ("cold", "warm"):
        result = harness.run_task(task)
        if result.error:
            raise RuntimeError(result.error)
        first = result.turns[0]
        timings[label + "_calls"] = first.tool_calls
        timings[label + "_cached"] = first.tokens_cached
        offset = ready_ms if label == "cold" else 0
        timings[label + "_ms"] = offset + first.elapsed_ms if first.n_tool_calls else None
    return timings


def run_suite(args, name, cfg):
    mode = args.mode
    measured = mode in {"pi", "startup", "threads", "characterize"}
    cores = args.cores if measured else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = args.output.resolve() / name / mode / stamp
    folder.mkdir(parents=True)
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"{name} / {mode} -> {folder}", flush=True)
    if mode == "config":
        return
    harness = make_harness(cfg, seed=args.seeds[0])
    if mode == "lengths" and not harness.long_context:
        raise ValueError("Choose a long-context configuration for lengths")
    log = folder / "server.log"
    info = snapshot_stack(config)
    info["platform"], info["is_pi"] = platform_name()
    info["cores"] = cores
    info["mode"] = mode
    info["seeds"] = args.seeds
    with local_server(config, cfg, harness.client, log, cores=cores) as ready_ms:
        info["buffers_mib"] = buffer_sizes(log)
        sampler = [sys.executable, "scripts/sample_device.py", "wrap", "--dir", str(folder), "--"]
        common = [sys.executable, "scripts/run_harness.py", "--config", str(config)]
        if mode == "startup":
            info.update(startup_times(harness, ready_ms))
        elif mode in ("threads", "characterize"):
            lengths = "512" if mode == "threads" else cfg["pi_scenarios"]["characterize"]["lengths"]
            subprocess.run(sampler + [sys.executable, "scripts/characterize_baseline.py",
                           "--config", str(config), "--lengths", lengths], check=True, cwd=ROOT)
        elif mode == "pi":
            # One archive per task makes integrated energy a per-session measurement.
            tests = load_jsonl(ROOT / cfg["tasks"]["test"])
            ids = [task["id"] for task in tests]
            selected = args.tasks or [ids[0]]
            if selected == ["all"]:
                selected = ids
            if set(selected) - set(ids):
                raise ValueError("Choose held-out task IDs or 'all'")
            for task_id in selected:
                subprocess.run(sampler + common + ["--split", "test", "--task-id", task_id,
                               "--seed", str(args.seeds[0])], cwd=ROOT, check=True)
        elif mode == "lengths":
            for split, options in (("long_extra", []), ("test", ["--task-id", "multi_turn_long_context_118"])):
                subprocess.run(common + ["--out-dir", str(folder), "--split", split, "--check-template",
                               "--seed", str(args.seeds[0]), *options], cwd=ROOT, check=True)
        else:
            for seed in args.seeds:
                dest = folder / f"seed-{seed}"
                cmd = common + ["--out-dir", str(dest), "--split", "test", "--seed", str(seed)]
                if mode == "isolated":
                    cmd.append("--teacher-forced")
                subprocess.run(cmd, check=True, cwd=ROOT)
                subprocess.run([sys.executable, "scripts/score_sessions.py", str(dest / "test"),
                                "--out", str(dest / "accuracy.json")], check=True, cwd=ROOT)
    # Compute checksums outside the timing and power windows.
    info.update(provenance(ROOT, ROOT / cfg["gguf"]))
    (folder / "completed.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["config", "accuracy", "isolated", "lengths", "pi",
                                         "startup", "threads", "characterize"])
    parser.add_argument("stacks", nargs="+")
    parser.add_argument("--tasks", nargs="+", help="Pi task IDs or all. Defaults to task 118.")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--cores", default="0-3", help="Pi taskset CPU list")
    parser.add_argument("--output", type=Path, default=ROOT / "results/final")
    args = parser.parse_args()
    accuracy = args.mode in ("accuracy", "isolated")
    args.seeds = args.seeds or ([1, 2, 3] if accuracy else [1])
    if len(set(args.seeds)) != len(args.seeds) or (not accuracy and len(args.seeds) != 1):
        parser.error("Use distinct accuracy seeds and a single seed for other modes")
    if args.tasks and args.mode != "pi":
        parser.error("--tasks is for the Pi sampler")
    recipes = yaml.safe_load((ROOT / "configs/final.yaml").read_text(encoding="utf-8"))
    recipes.update(course_recipes(recipes))
    if set(args.stacks) - set(recipes):
        parser.error("Choose stacks from configs/final.yaml")
    if args.mode == "threads" and args.stacks not in (["baseline"], ["a1_baseline"]):
        parser.error("Use threads baseline for the four-thread 512-token check")
    failed = []
    for name in args.stacks:
        # One failed stack (context overflow, missing GGUF, ...) must not cancel
        # the rest of an overnight queue. It gets no completed.json.
        try:
            run_suite(args, name, resolve_stack(name, recipes))
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name} / {args.mode}: {exc}", file=sys.stderr, flush=True)
            failed.append(name)
    if failed:
        sys.exit(f"Failed stacks, no completed.json written: {' '.join(failed)}")


if __name__ == "__main__":
    main()
