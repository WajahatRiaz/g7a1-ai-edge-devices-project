#!/usr/bin/env python3
"""Pareto plots for the per-change metric table (A1 handout, Expected Outcomes).

One point per stack: accuracy (higher is better) against a cost read from the Pi
dashboard (session wall time, energy per session, peak RSS; lower is better).
A stack is on the Pareto front when no other stack is at least as good on both axes
and strictly better on one.

Cost comes from the held-out Pi run of one task (default 118). Accuracy comes from
that same run, or from a 12-test split run on the host (handout: accuracy may run on a
host with identical weights) passed as --accuracy CONFIG_NAME=RESULTS_DIR.

  python scripts/pareto.py
  python scripts/pareto.py --accuracy week2_q8_prompt_cache=/content/results/q8_prompt_cache

  python scripts/pareto.py --host-accuracy docs/data/host_accuracy/colab_t4_2026-12-18.json

With --accuracy or --host-accuracy, stacks without a split run show no accuracy (one source per plot).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COSTS = {
    "wall_min": "Session wall time (min, Pi)",
    "energy_kj": "Energy per session (kJ, Pi)",
    "peak_gib": "Peak memory (GiB, Pi)",
}


def _seconds(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def load_stacks(dashboard: dict, task_id: str) -> dict[str, dict]:
    """Latest held-out Pi run of task_id per config, with its cost and held-out accuracy."""
    stacks: dict[str, dict] = {}
    for run in sorted(dashboard.get("runs", []), key=lambda r: r["id"]):
        sessions = run.get("sessions") or []
        if run.get("kind") != "held_out" or not sessions or sessions[0].get("task_id") != task_id:
            continue
        session, device, stack = sessions[0], run.get("device") or {}, run["stack"]
        wall_ms = session.get("wall_ms")
        wall_s = wall_ms / 1000 if wall_ms else _seconds(run["started_at"], run["ended_at"])
        acc = session.get("accuracy") or {}
        total = acc.get("turns_total")
        stacks[stack["config_name"]] = {
            "config": stack["config_name"],
            "weights": stack.get("weights"),
            "run_id": run["id"],
            "exit_code": run.get("exit_code"),
            "wall_min": wall_s / 60,
            "energy_kj": (device.get("energy_j") or 0) / 1000 or None,
            "peak_gib": (device.get("peak_memory_bytes") or 0) / 2**30 or None,
            "coarse_power": (device.get("interval_s") or 0) >= 60,
            "accuracy": acc["turns_ok"] / total if total else None,
            "sessions": f"{int(acc['session_success'])}/1" if total else "",
            "accuracy_source": f"held-out {task_id}" if total else "",
        }
    return stacks


def load_split_accuracy(results_dir: Path) -> dict:
    """Per-turn accuracy and session success over the harness logs of one split run."""
    logs = sorted(p for p in results_dir.rglob("*.json") if p.name != "summary.json")
    ok = total = success = n = 0
    for path in logs:
        log = json.loads(path.read_text(encoding="utf-8"))
        scores = log.get("scores") or {}
        if not scores.get("turns_total"):
            continue
        n += 1
        ok += scores["turns_ok"]
        total += scores["turns_total"]
        success += bool(scores.get("session_success"))
    if not total:
        raise SystemExit(f"No scored session logs under {results_dir}")
    return {"accuracy": ok / total, "sessions": f"{success}/{n}", "accuracy_source": f"{n}-task split (host)"}


def load_host_accuracy(path: Path) -> dict[str, dict]:
    """docs/data/host_accuracy/*.json -> {config_name: accuracy fields}, names read from each YAML."""
    import yaml

    data = json.loads(path.read_text(encoding="utf-8"))
    cols = data["columns"]
    out = {}
    for cfg_path, tasks in data["configs"].items():
        name = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))["name"]
        rows = [dict(zip(cols, row)) for row in tasks.values()]
        ok = sum(r["turns_ok"] for r in rows)
        total = sum(r["turns_total"] for r in rows)
        out[name] = {"accuracy": ok / total, "sessions": f"{sum(bool(r['success']) for r in rows)}/{len(rows)}",
                     "accuracy_source": f"{len(rows)}-task split (host)"}
    return out


def pareto_front(points: list[dict], cost: str, gain: str = "accuracy") -> list[dict]:
    """Points no other point beats: cost <= and gain >= with at least one strict."""
    usable = [p for p in points if p.get(cost) is not None and p.get(gain) is not None]
    front = [
        p for p in usable
        if not any(
            q[cost] <= p[cost] and q[gain] >= p[gain] and (q[cost] < p[cost] or q[gain] > p[gain])
            for q in usable
        )
    ]
    return sorted(front, key=lambda p: p[cost])


def write_table(stacks: list[dict], path: Path) -> None:
    cols = ["config", "weights", "accuracy", "sessions", "accuracy_source", "wall_min",
            "energy_kj", "peak_gib", "coarse_power", "exit_code", "run_id"]
    for cost in COSTS:
        cols.append(f"front_{cost}")
    fronts = {cost: {p["config"] for p in pareto_front(stacks, cost)} for cost in COSTS}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in stacks:
            row = {k: s.get(k) for k in cols}
            for cost in COSTS:
                row[f"front_{cost}"] = s["config"] in fronts[cost]
            w.writerow(row)


def plot(stacks: list[dict], cost: str, path: Path, task_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scored = [s for s in stacks if s["accuracy"] is not None and s.get(cost) is not None]
    front = pareto_front(scored, cost)
    on_front = {s["config"] for s in front}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for s in scored:
        hit = s["config"] in on_front
        ax.scatter(s[cost], s["accuracy"] * 100, s=60, zorder=3,
                   color="#1f77b4" if hit else "#9aa0a6", marker="o" if hit else "x")
        label = s["config"].replace("week2_", "") + (" *" if s["coarse_power"] and cost == "energy_kj" else "")
        ax.annotate(label, (s[cost], s["accuracy"] * 100), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    if front:
        ax.step([p[cost] for p in front], [p["accuracy"] * 100 for p in front],
                where="post", color="#1f77b4", alpha=0.6, label="Pareto front")
        ax.legend(loc="lower right", fontsize=8)
    if cost != "peak_gib":
        ax.set_xscale("log")
    ax.set_xlabel(COSTS[cost])
    ax.set_ylabel("Per-turn accuracy (%)")
    ax.set_ylim(-5, 105)
    missing = [s["config"].replace("week2_", "") for s in stacks if s["accuracy"] is None]
    sources = sorted({s["accuracy_source"] for s in scored})
    note = f"Cost: held-out {task_id} on the Pi. Accuracy: {', '.join(sources) or 'none'}."
    if missing:
        note += f"\nNo accuracy yet: {', '.join(missing)}"
    if cost == "energy_kj" and any(s["coarse_power"] for s in scored):
        note += "\n* power sampled every 600 s (coarse energy)"
    ax.set_title("A1 stacks: accuracy vs " + COSTS[cost].split(" (")[0].lower(), fontsize=11)
    fig.text(0.01, 0.01, note, fontsize=7, color="#555555", va="bottom")
    fig.tight_layout(rect=(0, 0.08 + 0.03 * note.count("\n"), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dashboard", type=Path, default=ROOT / "docs/data/dashboard.json")
    parser.add_argument("--task", default="multi_turn_long_context_118", help="Held-out task for Pi cost")
    parser.add_argument("--accuracy", action="append", default=[], metavar="CONFIG=DIR",
                        help="Override accuracy with a split run (session logs under DIR)")
    parser.add_argument("--host-accuracy", type=Path, metavar="JSON",
                        help="Split accuracy file, e.g. docs/data/host_accuracy/colab_t4_2026-12-18.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/final_report/figures")
    parser.add_argument("--no-plots", action="store_true", help="Write the CSV only")
    args = parser.parse_args()

    stacks = load_stacks(json.loads(args.dashboard.read_text(encoding="utf-8")), args.task)
    overrides = load_host_accuracy(args.host_accuracy) if args.host_accuracy else {}
    for name in overrides:
        if name not in stacks:
            raise SystemExit(f"{name}: no held-out Pi run of {args.task} in the dashboard")
    for item in args.accuracy:
        name, _, folder = item.partition("=")
        if name not in stacks:
            raise SystemExit(f"{name}: no held-out Pi run of {args.task} in the dashboard ({', '.join(stacks)})")
        overrides[name] = load_split_accuracy(Path(folder))
    if overrides:
        # One accuracy source per plot: a single held-out task is not comparable to a split.
        for name, stack in stacks.items():
            stack.update(overrides.get(name) or {"accuracy": None, "sessions": "", "accuracy_source": ""})
    rows = sorted(stacks.values(), key=lambda s: s["wall_min"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(rows, args.out / "pareto.csv")
    print(f"{'config':32} {'acc':>6} {'sessions':>8} {'min':>7} {'kJ':>7} {'GiB':>5}  source")
    for s in rows:
        acc = f"{s['accuracy']:.0%}" if s["accuracy"] is not None else "-"
        print(f"{s['config']:32} {acc:>6} {s['sessions']:>8} {s['wall_min']:7.1f} "
              f"{s['energy_kj'] or 0:7.1f} {s['peak_gib'] or 0:5.2f}  {s['accuracy_source']}")
    for cost in COSTS:
        print(f"front ({cost}): {[p['config'] for p in pareto_front(rows, cost)]}")
    if not args.no_plots:
        for cost in COSTS:
            plot(rows, cost, args.out / f"pareto_{cost}.png", args.task)
        print(f"wrote {args.out}/pareto.csv and pareto_*.png")


if __name__ == "__main__":
    main()
