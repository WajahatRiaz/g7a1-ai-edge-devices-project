"""Combine A1 host accuracy and Pi measurements from completed final_runs suites."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def accuracy(folder, expected, isolated):
    sessions = [read(path) for path in sorted((folder / "test").glob("*.json"))
                if path.name != "summary.json"]
    if len(sessions) != len(expected) or {s["task_id"] for s in sessions} != expected:
        raise ValueError(f"Incomplete test split in {folder}")
    if any(s.get("error") or not (s.get("scores") or {}).get("scored")
           or s["teacher_forced"] != isolated for s in sessions):
        raise ValueError(f"Unscored or mismatched test record in {folder}")
    turns = [t for s in sessions for t in s["scores"]["turns"] if t["ok"] is not None]
    calls = [v for s in sessions for t in s["turns"] for v in t["call_validity"]]
    stats = {
        "turns_ok": sum(t["ok"] for t in turns), "turns_total": len(turns),
        "turn_accuracy": mean(t["ok"] for t in turns),
        "args_exact": mean(t["call_match"]["args_exact"] for t in turns),
        "names_exact": mean(t["call_match"]["names_exact"] for t in turns),
        "validity": mean(c["ok"] for c in calls) if calls else None,
        "calls": len(calls),
    }
    if not isolated:
        passed = sum(s["scores"]["session_success"] for s in sessions)
        stats.update(sessions_ok=passed, sessions_total=len(sessions),
                     session_success=passed / len(sessions),
                     functional_success=mean(s["success"] for s in sessions))
        for session in sessions:
            if session.get("success_check_detail") is not None:
                stats[session["task_id"]] = int(session["success"])
    return stats


def device_metrics(session, device, info, bandwidth):
    if not device.get("is_raspberry_pi"):
        raise ValueError("Only Pi measurements can supply performance metrics")
    requests = session["turns"]
    n_turns = len({t["turn_index"] for t in requests})
    wall = session["wall_ms"] / 1000
    energy = device["energy_j"]
    metrics = {
        "time_s": wall, "energy_j": energy, "peak_bytes": device["peak_memory_bytes"],
        "power_w": energy / device["duration_s"] if energy is not None and device["duration_s"] else None,
        "max_c": device["temp_c_max"], "throttled": ",".join(device["throttled_during"]),
        "first_call_ms": session["first_call_ms"], "pi_success": session["success"],
        "turn_ms": session["wall_ms"] / n_turns,
    }
    for key in ("prefill_ms", "decode_ms", "tool_ms"):
        values = [t[key] for t in requests]
        metrics[key] = (sum(v or 0 for v in values) / n_turns
                        if key == "tool_ms" or None not in values else None)
    # Approximate weight + KV transfers at each request's actual context length.
    buffers = info["buffers_mib"]
    if bandwidth and "model" in buffers and "KV" in buffers:
        decoded = [t for t in requests if t["decode_ms"] and t["completion_tokens"] and t["prompt_tokens"]]
        if decoded:
            traffic_mib = sum(t["completion_tokens"] * (
                buffers["model"] + buffers["KV"] *
                (t["prompt_tokens"] + (t["completion_tokens"] - 1) / 2) / info["context_size"]
            ) for t in decoded)
            gbps = traffic_mib * 2**20 / 1e6 / sum(t["decode_ms"] for t in decoded)
            metrics.update(estimated_decode_gbps=gbps, measured_copy_gbps=bandwidth,
                           decode_share_of_copy=gbps / bandwidth)
    return metrics


def full_split_metrics(samples, expected):
    """One device measurement per held-out task, with no partial averages."""
    if set(samples) != expected:
        return {}
    seeds = {sample["seed"] for sample in samples.values()}
    if len(seeds) != 1:
        raise ValueError("Pi tasks for one configuration must share a seed")
    result = {"pi_task": "all", "pi_seed": seeds.pop()}
    for key in ("time_s", "energy_j", "power_w", "first_call_ms", "turn_ms", "prefill_ms",
                "decode_ms", "tool_ms", "peak_bytes", "max_c", "pi_success"):
        values = [sample[key] for sample in samples.values()]
        if None in values:
            result[key] = None
        else:
            result[key] = max(values) if key in ("peak_bytes", "max_c") else mean(values)
    result["throttled"] = ",".join(sorted({flag for sample in samples.values()
                                           for flag in sample["throttled"].split(",") if flag}))
    return result


def plot(rows, destination):
    import matplotlib.pyplot as plt

    panels = [("time_s", "Session time (s)"), ("energy_j", "Energy (J)"),
              ("peak_bytes", "Peak server RSS (GiB)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, layout="constrained")
    for axis, (key, label) in zip(axes, panels):
        points = []
        for row in rows:
            if row.get("session_success") is None or row.get(key) is None:
                continue
            cost = row[key] / (2**30 if key == "peak_bytes" else 1)
            points.append((cost, row["session_success"] * 100, row["stack"]))
        best = -1
        frontier = []
        for x, y, name in sorted(points, key=lambda p: (p[0], -p[1])):
            axis.scatter(x, y, color="#135c81")
            axis.annotate(name, (x, y), xytext=(4, 5), textcoords="offset points", fontsize=8)
            if y > best:
                frontier.append((x, y))
                best = y
        if frontier:
            axis.plot(*zip(*frontier), color="#be612a", linewidth=1.4)
        axis.set_xlabel(label)
        axis.set_ylim(-3, 108)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Held-out BFCL session success (%)")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/final")
    parser.add_argument("--pi-task", default="multi_turn_long_context_118",
                        help="Held-out task ID, or all for complete split comparisons")
    parser.add_argument("--decisions", type=Path, help="CSV with stack,decision,reason columns")
    parser.add_argument("--plots", action="store_true", help="Requires matplotlib on the host")
    args = parser.parse_args()
    root = args.root
    expected = set(read(ROOT / "data/tasks/split_summary.json")["test_ids"])
    if args.pi_task != "all" and args.pi_task not in expected:
        parser.error("Unknown held-out Pi task")
    bandwidth_path = root / "profile/bandwidth.json"
    bandwidth = read(bandwidth_path)["copy_gbps"] if bandwidth_path.exists() else None
    rows = {}
    split_identity = None
    identities = {}
    seeds = defaultdict(dict)
    pi_samples = defaultdict(dict)
    sweeps = []
    details = []
    for path in sorted(root.glob("*/*/*/completed.json")):
        info = read(path)
        name, mode = info["config_name"], info["mode"]
        run = path.parent
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        split = (info["test_sha256"], info["filler_sha256"], info["gorilla_commit"])
        if split_identity is not None and split_identity != split:
            raise ValueError("Test split or BFCL backends differ between stacks")
        split_identity = split
        identity = (info["gguf_sha256"], info["llama_cpp_commit"], info["gorilla_commit"],
                    cfg["server"], cfg["client"], cfg["context_size"], info.get("test_sha256"),
                    info.get("filler_sha256"), info["project_commit"])
        if identities.setdefault(name, identity) != identity:
            raise ValueError(f"Mixed model, code, split or configuration for {name}. Use a separate results root.")
        row = rows.setdefault(name, {
            "stack": name, "parent": info["parent_baseline"], "gguf_sha256": info["gguf_sha256"],
            "long_context": info["long_context"], "context_policy": info["context_policy"],
            "gguf": info["gguf"], "context_size": info["context_size"],
            "cache_prompt": info["cache_prompt"], "output_budget": info["output_budget"],
            "kv_k": info.get("cache_type_k", "f16"), "kv_v": info.get("cache_type_v", "f16"),
            "pass_tools_api": cfg["client"].get("pass_tools_api", True),
            "gguf_bytes": info["gguf_bytes"], "decision": "pending", "reason": "",
        })
        if mode in ("accuracy", "isolated"):
            for seed in info["seeds"]:
                seeds[name, mode][seed] = accuracy(run / f"seed-{seed}", expected, mode == "isolated")
        if mode in ("threads", "characterize") and info.get("is_pi"):
            measurements = read(next(run.glob("history/*/characterization.json")))["measurements"]
            sweeps.extend({"stack": name, "run": run.name, **m} for m in measurements)
            sample = measurements[0]
            row["control_prompt_tokens"] = sample["prompt_n"]
            row["four_thread_512_decode_tps"] = sample["predicted_per_second"]
            row.update({f"{key}_mib": value for key, value in info["buffers_mib"].items()})
            if bandwidth and "model" in info["buffers_mib"] and "KV" in info["buffers_mib"]:
                buffers = info["buffers_mib"]
                context = sample["prompt_n"] + (sample["predicted_n"] - 1) / 2
                mib = buffers["model"] + buffers["KV"] * context / info["context_size"]
                gbps = mib * 2**20 * sample["predicted_per_second"] / 1e9
                row.update(estimated_512_gbps=gbps, measured_copy_gbps=bandwidth,
                           control_share_of_copy=gbps / bandwidth)
        if mode == "startup" and info.get("is_pi"):
            row.update(cold_ms=info["cold_ms"], warm_ms=info["warm_ms"],
                       ready_ms=info["server_ready_ms"], startup_seed=info["seeds"][0])
        if mode not in ("pi", "lengths"):
            continue
        for log in sorted(run.rglob("*.json")):
            if log.parent.name not in ("test", "long_extra") or log.name == "summary.json":
                continue
            session = read(log)
            record = {"stack": name, "run": run.name, "mode": mode,
                      "task": session["task_id"], "success": session["success"],
                      "final_prompt_tokens": session["final_prompt_tokens"],
                      "in_target_band": session["in_target_band"], **session["cache_check"]}
            if mode == "pi":
                device = read(log.parent.parent / "device.json")
                metrics = device_metrics(session, device, info, bandwidth)
                record.update(metrics, seed=session["seed"])
                pi_samples[name][record["task"]] = dict(metrics, seed=session["seed"])
                row.update({f"{key}_mib": value for key, value in info["buffers_mib"].items()})
            details.append(record)
    if not rows:
        parser.error("No completed final_runs suites in this results root")
    for name, row in rows.items():
        samples = pi_samples[name]
        row["pi_tasks_measured"] = len(samples)
        row["pi_tasks_missing"] = ",".join(sorted(expected - samples.keys()))
        if args.pi_task == "all":
            row.update(full_split_metrics(samples, expected))
        elif args.pi_task in samples:
            selected = samples[args.pi_task].copy()
            pi_seed = selected.pop("seed")
            row.update(pi_task=args.pi_task, pi_seed=pi_seed, **selected)
    by_seed = []
    for (name, mode), samples in seeds.items():
        prefix = "isolated_" if mode == "isolated" else ""
        rows[name][prefix + "seeds"] = ",".join(map(str, sorted(samples)))
        for seed, stats in samples.items():
            by_seed.append({"stack": name, "mode": mode, "seed": seed, **stats})
        for metric in next(iter(samples.values())):
            values = [sample.get(metric) for sample in samples.values()]
            if None not in values:
                rows[name][prefix + metric] = mean(values)
                if len(values) > 1:
                    rows[name][prefix + metric + "_sd"] = stdev(values)
    for row in rows.values():
        if row.get("seeds") and row.get("seeds") == row.get("isolated_seeds"):
            row["isolated_gain"] = row["isolated_turn_accuracy"] - row["turn_accuracy"]
    if args.decisions:
        with args.decisions.open(encoding="utf-8-sig") as handle:
            for decision in csv.DictReader(handle):
                rows[decision["stack"]].update(decision=decision["decision"], reason=decision["reason"])
    for row in rows.values():
        parent = rows.get(row["parent"], {})
        if not parent:
            continue
        fields = ("gguf", "cache_prompt", "context_size", "long_context", "context_policy",
                  "output_budget", "kv_k", "kv_v", "pass_tools_api")
        row["change"] = ", ".join(f"{k}={row[k]}" for k in fields if row[k] != parent[k])
        if any(row[k] != parent[k] for k in ("long_context", "pass_tools_api")):
            continue
        for metric in ("session_success", "turn_accuracy", "validity", "time_s", "energy_j", "peak_bytes",
                       "power_w", "max_c", "turn_ms", "prefill_ms", "decode_ms", "tool_ms", "cold_ms", "warm_ms"):
            if metric in ("session_success", "turn_accuracy", "validity"):
                if row.get("seeds") != parent.get("seeds"):
                    continue
            elif metric in ("cold_ms", "warm_ms"):
                if row.get("startup_seed") != parent.get("startup_seed"):
                    continue
            elif row.get("pi_seed") != parent.get("pi_seed"):
                continue
            if row.get(metric) is not None and parent.get(metric) is not None:
                row["delta_" + metric] = row[metric] - parent[metric]
    write_table(root / "lineage.csv", list(rows.values()))
    write_table(root / "seeds.csv", by_seed)
    write_table(root / "sessions.csv", details)
    write_table(root / "sweeps.csv", sweeps)
    if args.plots:
        matched = [row for row in rows.values() if "time_s" in row and "session_success" in row]
        if not matched:
            parser.error("Pareto plots require Pi measurements paired with accuracy results")
        for long_context, native, filename in ((False, True, "pareto.png"),
                                                (True, True, "pareto-long.png"),
                                                (True, False, "pareto-a1.png")):
            group = [row for row in matched if row["long_context"] == long_context
                     and row["pass_tools_api"] == native]
            if not group:
                continue
            if len({(row["seeds"], row["pi_seed"]) for row in group}) != 1:
                parser.error(f"Use matching accuracy and Pi seeds for {filename}")
            plot(group, root / filename)


if __name__ == "__main__":
    main()
