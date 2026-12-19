"""Thinking limits on the train tasks: Q4_K_M + train imatrix, filter, prompt cache, 16k.

Only the thinking limit changes between setups. The 12 test tasks are not used here, so
they stay a fair final check. Times are host times, not Pi times.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import yaml

import run_local_tasks as local
from managed_server import local_server
from run_harness import ROOT, make_harness

LIMITS = {"q4": None, "q4_t512": 512, "q4_t256": 256, "q4_t128": 128}
MESSAGE = "\nI have thought enough. I will act now.\n"  # sent when the limit is reached
KEYS = ["turn_accuracy", "session_success", "generated_tokens", "prompt_tokens_processed", "call_validity", "errors"]


def run_one(name, seed, port, out, limit):
    os.environ["LLAMA_ARG_CACHE_RAM"] = "2048"
    if LIMITS[name] is not None:
        os.environ["LLAMA_ARG_THINK_BUDGET"] = str(LIMITS[name])
        os.environ["LLAMA_ARG_THINK_BUDGET_MESSAGE"] = MESSAGE
    folder = out / name / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = local.config_for("q4_imatrix_filter", port)
    cfg["name"] = name
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.startswith("LLAMA_ARG")}
    (folder / "server_env.json").write_text(json.dumps(env), encoding="utf-8")
    cmd = [sys.executable, "scripts/run_harness.py", "--config", str(config), "--split", "train",
           "--seed", str(seed), "--out-dir", str(folder)] + (["--limit", str(limit)] if limit else [])
    started = time.time()
    with local_server(config, cfg, make_harness(cfg, seed=seed).client, folder / "server.log"):
        with (folder / "harness.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=log).returncode
    if not (folder / "train/summary.json").exists():
        raise RuntimeError(f"{name} seed {seed}: see {folder}/harness.log")
    info = {"seconds": round(time.time() - started, 1), "rc": code}
    (folder / "done.json").write_text(json.dumps(info), encoding="utf-8")


def summarize(out):
    report = {}
    for name in LIMITS:
        folders = [p.parent for p in sorted((out / name).glob("seed-*/done.json"))]
        if not folders:
            continue
        sessions = [local.load(f, "train") for f in folders]
        stats = [local.seed_stats(s) for s in sessions]
        report[name] = {"thinking_limit": LIMITS[name], "seeds": len(folders), "sessions_per_seed": len(sessions[0]),
                        "train": {k: local.spread([s[k] for s in stats]) for k in KEYS}}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, row in report.items():
        print(name, *(f"{k}={row['train'][k]['mean']}" for k in KEYS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=3, help="Servers at once; three used 9.4 GB of VRAM")
    parser.add_argument("--limit", type=int, help="Tasks per run, for a smoke test")
    parser.add_argument("--out", type=Path, default=ROOT / "results/thinking_limits")
    parser.add_argument("--summarize", action="store_true", help="Only summarize finished runs")
    parser.add_argument("--one", nargs=3, metavar=("SETUP", "SEED", "PORT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.one:
        return run_one(args.one[0], int(args.one[1]), int(args.one[2]), out, args.limit)
    codes = []
    if not args.summarize:
        ports = Queue()
        for i in range(args.workers):
            ports.put(8111 + i)

        def job(seed, name):
            if (out / name / f"seed-{seed}/done.json").exists():
                return 0
            port = ports.get()
            try:  # One process per server, because the limit is an environment setting.
                cmd = [sys.executable, __file__, "--out", str(out), "--one", name, str(seed), str(port)]
                return subprocess.run(cmd + (["--limit", str(args.limit)] if args.limit else [])).returncode
            finally:
                ports.put(port)

        with ThreadPoolExecutor(args.workers) as pool:
            codes = list(pool.map(lambda j: job(*j), [(s, n) for s in args.seeds for n in LIMITS]))
    summarize(out)
    raise SystemExit(any(codes))


if __name__ == "__main__":
    main()
