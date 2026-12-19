"""Tasks 3e, 5b, 6 and 7 on a host: one matched, single-change comparison per task.

Every condition starts from configs/experiments/q8_prompt_cache.yaml and changes only
what its row in CONDITIONS says. Sessions are scored by the normal harness. Host speed,
memory and power are not Pi measurements and are left out of the summary.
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
from statistics import mean, stdev

import yaml

from managed_server import local_server
from run_harness import ROOT, make_harness

from a1_agent.scoring import decode_turns, score_isolated_turns, score_session

BASE = ROOT / "configs/experiments/q8_prompt_cache.yaml"
CONTEXT = 16384  # The Pi window. 32k leaves too little of its 8 GB free.
Q8 = "models/qwen3-1.7b-q8_0.gguf"
FILTER = {"context_policy": "filter", "output_budget": 4000}
# name: (gguf, long-context backends, context policy, teacher forced)
CONDITIONS = {
    "free_long_full": (Q8, True, {"context_policy": "full"}, False),
    "isolated_long_full": (Q8, True, {"context_policy": "full"}, True),
    "free_short": (Q8, False, {"context_policy": "full"}, False),
    "isolated_short": (Q8, False, {"context_policy": "full"}, True),
    "free_long_filter": (Q8, True, FILTER, False),
    "drop2_filter": ("models/qwen3-1.7b-drop2-q8_0.gguf", True, FILTER, False),
    "drop2_recovered_filter": ("models/qwen3-1.7b-drop2-recovered-q8_0.gguf", True, FILTER, False),
    "q4_filter": ("models/qwen3-1.7b-q4_k_m.gguf", True, FILTER, False),
    "q4_imatrix_filter": ("models/qwen3-1.7b-q4_k_m_imatrix_train.gguf", True, FILTER, False),
}
# 3e is a 2x2: (mistakes carry over or not) x (long or short tool outputs).
TASKS = {
    "3e": ["free_long_full", "isolated_long_full", "free_short", "isolated_short"],
    "7": ["free_long_full", "free_long_filter"],
    "6": ["free_long_filter", "drop2_filter", "drop2_recovered_filter"],
    "5b": ["free_long_filter", "q4_filter", "q4_imatrix_filter"],
}


def config_for(name, port):
    gguf, long_context, policy, _ = CONDITIONS[name]
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg.update(name=name, gguf=gguf, context_size=CONTEXT, context_size_max=CONTEXT)
    cfg["client"].update(policy, long_context=long_context)
    cfg["server"]["port"] = port
    cfg["pi_scenarios"]["export"]["git_push"] = False
    return cfg


def run_job(out, name, seed, ports, limit):
    folder = out / name / f"seed-{seed}"
    if (folder / "done.json").exists():
        return f"skip {name} seed {seed}"
    port = ports.get()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        cfg = config_for(name, port)
        config = folder / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        forced = CONDITIONS[name][3]
        # Context overflow is a result for the full policy, so the harness exit code is kept.
        splits = ["test"] if forced or name == "free_short" else ["test", "long_extra"]
        started, codes = time.time(), {}
        with local_server(config, cfg, make_harness(cfg, seed=seed).client, folder / "server.log"):
            with (folder / "harness.log").open("w", encoding="utf-8") as log:
                for split in splits:
                    cmd = [sys.executable, "scripts/run_harness.py", "--config", str(config),
                           "--split", split, "--seed", str(seed), "--out-dir", str(folder)]
                    cmd += ["--teacher-forced"] * forced
                    cmd += ["--limit", str(limit)] if limit else []
                    codes[split] = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=log).returncode
                    if not (folder / split / "summary.json").exists():
                        raise RuntimeError(f"{name} seed {seed} {split}: see {folder}/harness.log")
        info = {"seconds": round(time.time() - started, 1), "exit_codes": codes, "limit": limit}
        (folder / "done.json").write_text(json.dumps(info), encoding="utf-8")
        return f"done {name} seed {seed} {info}"
    finally:
        ports.put(port)


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": round(mean(values), 4), "sd": round(stdev(values), 4) if len(values) > 1 else None,
            "per_seed": [round(v, 4) for v in values]}


def load(folder, split):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / split).glob("*.json"))
            if p.name != "summary.json"]


def finished_scores(session, task):
    """Scores for the turns a session finished. An error leaves its turn and later ones out."""
    if not session["error"]:
        return (session["scores"] or {}).get("turns") or []
    if not task.get("ground_truth"):
        return []
    records = session["turns"]
    # A last request that made calls was waiting for the reply that failed.
    cut = (records[-1]["turn_index"] + (not records[-1]["n_tool_calls"])) if records else 0
    kept = [t for t in records if t["turn_index"] < cut]
    scorer = score_isolated_turns if session["teacher_forced"] else score_session
    scored = scorer(task, decode_turns(kept, len(task["question"])), long_context=bool(session["long_context"]))
    return [t for t in scored["turns"] if t["turn"] < cut]


def seed_stats(sessions):
    """Errored sessions count as failures. Turns they finished are scored; the rest are wrong."""
    tasks = {json.loads(line)["id"]: json.loads(line) for split in ("train", "test", "long_extra")
             for line in (ROOT / f"data/tasks/{split}.jsonl").read_text(encoding="utf-8").splitlines() if line}
    reached = ok = total = clean_ok = clean_n = after_ok = after_n = valid = calls = success = 0
    for s in sessions:
        judged = sum(bool(g) for g in tasks[s["task_id"]].get("ground_truth") or [])
        scores = s["scores"] or {}
        total += judged
        failed = False
        for turn in finished_scores(s, tasks[s["task_id"]]):
            if turn["ok"] is None:
                continue
            reached += 1
            ok += turn["ok"]
            if failed:
                after_n, after_ok = after_n + 1, after_ok + turn["ok"]
            else:
                clean_n, clean_ok = clean_n + 1, clean_ok + turn["ok"]
            failed = failed or not turn["ok"]
        success += bool(scores.get("session_success"))
        checks = [v for t in s["turns"] for v in t["call_validity"]]
        valid, calls = valid + sum(bool(v["ok"]) for v in checks), calls + len(checks)
    forced = sessions[0]["teacher_forced"]
    finals = [s["final_prompt_tokens"] or 0 for s in sessions]
    peaks = [max((t["prompt_tokens"] or 0 for t in s["turns"]), default=0) for s in sessions]
    return {
        "session_success": None if forced else success / len(sessions),
        "turn_accuracy": ok / total if total else None,
        "turns_finished": reached / total if total else None,
        "accuracy_on_finished_turns": ok / reached if reached else None,
        "turn_accuracy_before_first_error": None if forced or not clean_n else clean_ok / clean_n,
        "turn_accuracy_after_first_error": None if forced or not after_n else after_ok / after_n,
        "call_validity": valid / calls if calls else None,
        "errors": sum(bool(s["error"]) for s in sessions) / len(sessions),
        "mean_final_prompt_tokens": mean(finals), "max_prompt_tokens": max(peaks),
        "sessions_reaching_16k": sum(p >= 16384 for p in peaks) / len(sessions),
        "prompt_tokens_processed": mean(sum(t["tokens_reprocessed"] or 0 for t in s["turns"]) for s in sessions),
        "generated_tokens": mean(sum(t["completion_tokens"] or 0 for t in s["turns"]) for s in sessions),
    }


def summarize(out):
    report = {}
    for name in CONDITIONS:
        folders = [p.parent for p in sorted((out / name).glob("seed-*/done.json"))]
        if not folders:
            continue
        tests = [load(f, "test") for f in folders]
        stats = [seed_stats(s) for s in tests]
        row = {"seeds": len(folders), "n_sessions_per_seed": len(tests[0]),
               "test": {k: spread([s[k] for s in stats]) for k in stats[0]}}
        early = [s for sessions in tests for s in sessions if s["success_check_detail"] or
                 s["task_id"].startswith("long_extra_0") and not s["teacher_forced"]]
        if early:
            row["early_detail"] = {t: [bool(s["success"]) for s in early if s["task_id"] == t]
                                   for t in sorted({s["task_id"] for s in early})}
        extras = [s for f in folders if (f / "long_extra").is_dir() for s in load(f, "long_extra")]
        if extras:
            row["long_extra"] = {t: [{"success": s["success"], "peak_prompt_tokens": max(
                (u["prompt_tokens"] or 0 for u in s["turns"]), default=0), "error": s["error"]}
                for s in extras if s["task_id"] == t] for t in sorted({s["task_id"] for s in extras})}
        report[name] = row
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    keys = ["session_success", "turn_accuracy", "turns_finished", "accuracy_on_finished_turns", "call_validity", "errors", "mean_final_prompt_tokens",
            "max_prompt_tokens", "prompt_tokens_processed"]
    lines = ["| condition | seeds | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for name, row in report.items():
        cells = []
        for key in keys:
            v = row["test"][key]
            cells.append("n/a" if v is None else f"{v['mean']:.0f}" if "tokens" in key else
                         f"{100 * v['mean']:.1f}%" + (f" ± {100 * v['sd']:.1f}" if v["sd"] is not None else ""))
        lines.append(f"| {name} | {row['seeds']} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", choices=[[], *TASKS], help="3e, 7, 6, 5b; none only summarizes")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=2, help="Servers at once; each needs about 7 GB of VRAM")
    parser.add_argument("--limit", type=int, help="Tasks per split, for a smoke test")
    parser.add_argument("--out", type=Path, default=ROOT / "results/local_tasks")
    args = parser.parse_args()
    os.environ.setdefault("LLAMA_ARG_CACHE_RAM", "2048")
    out = args.out.resolve()
    names = list(dict.fromkeys(n for t in args.tasks for n in TASKS[t]))
    ports = Queue()
    for i in range(args.workers):
        ports.put(8091 + i)
    failed = False
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_job, out, n, s, ports, args.limit) for s in args.seeds for n in names]
        for job in jobs:
            try:
                print(job.result(), flush=True)
            except Exception as exc:  # report every failed job, keep the others running
                failed = True
                print(f"FAILED {exc}", flush=True)
    summarize(out)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
