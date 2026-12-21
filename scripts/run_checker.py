"""Prompt rules, call checker and nudge on the final setup (Q8, prompt cache, filter, 16k).

Each setup adds one part to the one before. q4 is Q4_K_M with the train imatrix. Develop on the train tasks only; run the test
tasks once, after the checker is fixed. Times are host times, not Pi times.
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

SETUPS = {
    "q8": {},
    "q8_rules": {"rules": True},
    "q8_checker": {"rules": True, "checker": True},
    "q8_checker_nudge": {"rules": True, "checker": True, "nudge": True},
    "q4_rules": {"rules": True},
    "q4_checker_nudge": {"rules": True, "checker": True, "nudge": True},
    "ft_q8_rules": {"rules": True},
    "ft_q8_checker_nudge": {"rules": True, "checker": True, "nudge": True},
    "ft_q4_rules": {"rules": True},
    "ft_q4_checker_nudge": {"rules": True, "checker": True, "nudge": True},
}
# Fine-tuned weights from scripts/finetune_lora.py. The other setups use the original weights.
TUNED = {"ft_q8": "models/qwen3-1.7b-tools-q8_0.gguf", "ft_q4": "models/qwen3-1.7b-tools-q4_k_m_imatrix.gguf"}
KEYS = ["turn_accuracy", "session_success", "call_validity", "generated_tokens", "prompt_tokens_processed",
        "max_prompt_tokens", "errors"]


def run_one(name, seed, ports, out, split, limit):
    folder = out / name / f"seed-{seed}"
    if (folder / f"done_{split}.json").exists():
        return
    port = ports.get()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        cfg = local.config_for("q4_imatrix_filter" if "q4_" in name else "free_long_filter", port)
        cfg["name"] = name
        cfg["gguf"] = TUNED.get(name[:5], cfg["gguf"])
        cfg["client"].update(SETUPS[name])
        config = folder / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        cmd = [sys.executable, "scripts/run_harness.py", "--config", str(config), "--split", split,
               "--seed", str(seed), "--out-dir", str(folder)] + (["--limit", str(limit)] if limit else [])
        started = time.time()
        with local_server(config, cfg, make_harness(cfg, seed=seed).client, folder / f"server_{split}.log"):
            with (folder / f"harness_{split}.log").open("w", encoding="utf-8") as log:
                code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=log).returncode
        if not (folder / split / "summary.json").exists():
            raise RuntimeError(f"{name} seed {seed}: see {folder}/harness_{split}.log")
        info = {"seconds": round(time.time() - started, 1), "rc": code}
        (folder / f"done_{split}.json").write_text(json.dumps(info), encoding="utf-8")
    finally:
        ports.put(port)


def summarize(out, split):
    report = {}
    for name, parts in SETUPS.items():
        folders = [p.parent for p in sorted((out / name).glob(f"seed-*/done_{split}.json"))]
        if not folders:
            continue
        sessions = [local.load(f, split) for f in folders]
        stats = [local.seed_stats(s) for s in sessions]
        flat = [s for group in sessions for s in group]
        row = {k: local.spread([s[k] for s in stats]) for k in KEYS}
        row["blocked_calls_per_session"] = sum(len(t["blocked_calls"]) for s in flat for t in s["turns"]) / len(flat)
        row["nudges_per_session"] = sum(t["nudged"] for s in flat for t in s["turns"]) / len(flat)
        row["requests_per_session"] = sum(len(s["turns"]) for s in flat) / len(flat)
        row["early_detail"] = [[s["task_id"], s["seed"], s["success"]] for s in flat if s["success_check_detail"]]
        report[name] = {"parts": parts, "seeds": len(folders), "sessions_per_seed": len(sessions[0]), **row}
    (out / f"summary_{split}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, row in report.items():
        print(name, *(f"{k}={row[k]['mean']}±{row[k]['sd']}" for k in KEYS), row["turn_accuracy"]["per_seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=3, help="Servers at once")
    parser.add_argument("--limit", type=int, help="Tasks per run, for a smoke test")
    parser.add_argument("--out", type=Path, default=ROOT / "results/checker")
    args = parser.parse_args()
    os.environ.setdefault("LLAMA_ARG_CACHE_RAM", "2048")
    out = args.out.resolve()
    ports = Queue()
    for i in range(args.workers):
        ports.put(8131 + i)
    failed = False
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_one, n, s, ports, out, args.split, args.limit)
                for s in args.seeds for n in args.setups]
        for job in jobs:
            try:
                job.result()
            except Exception as exc:  # report every failed run, keep the others going
                failed = True
                print(f"FAILED {exc}", flush=True)
    summarize(out, args.split)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
