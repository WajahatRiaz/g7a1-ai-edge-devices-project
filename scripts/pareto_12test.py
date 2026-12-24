#!/usr/bin/env python3
"""Pareto plots for matched 12-test Pi runs.

Accuracy and cost come from the same 12-task exam on this Raspberry Pi.
A stack is on the front when no other stack is at least as good on both axes
and strictly better on one. Higher accuracy is better. Lower wall time, energy,
peak RSS, and average temperature are better. Higher decode tok/s is better.
Throttle is a flag list, so it is plotted as a bar chart, not a Pareto axis.

  python scripts/pareto_12test.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/plots"

# Finished Pi 12-tests with both scores and device traces.
KNOWN = [
    {
        "id": "q8_prompt_cache",
        "label": "Q8 + prompt cache",
        "history": ROOT / "results/baseline/history/2026-12-19T23-20-58Z",
        "sessions": ROOT / "results/baseline/history/2026-12-19T23-20-58Z/test",
    },
    {
        "id": "ft_q4_checker_prev",
        "label": "Fine-tuned Q4 + filter + checker (22 Dec)",
        "history": ROOT / "results/baseline/history/2026-12-22T13-16-51.802931Z",
        "sessions": ROOT / "results/checker_r4_pi_test/ft_q4_checker_nudge/seed-1/test",
    },
]

ITER_LABELS = {
    "q8_filter": "Q8 + cache + filter",
    "q8_checker": "Q8 + cache + filter + checker",
    "q4_imatrix_filter": "Q4 imatrix + cache + filter",
    "q4_imatrix_checker": "Q4 imatrix + cache + filter + checker",
    "ft_q4_checker": "Fine-tuned Q4 + imatrix + cache + filter + checker",
    "q4_filter": "Q4 + cache + filter",
    "q4_imatrix_train_filter": "Q4 train imatrix + cache + filter",
}

COSTS = {
    "wall_h": ("12-test wall time (h, Pi)", False),
    "energy_kj": ("12-test energy (kJ, Pi)", False),
    "peak_gib": ("Peak RSS (GiB, Pi)", False),
    "temp_c_avg": ("Average temperature (°C, Pi)", False),
    "decode_tok_s": ("Decode tok/s (12-test, Pi)", True),
}

BARS = {
    "wall_h": ("12-test wall time (h, Pi)", "Latency"),
    "energy_kj": ("12-test energy (kJ, Pi)", "Power"),
    "peak_gib": ("Peak RSS (GiB, Pi)", "Peak RSS"),
    "temp_c_avg": ("Average temperature (°C, Pi)", "Avg temp"),
}

THROTTLE_FLAGS = ("soft_temp_limit", "freq_capped", "throttled")


def score_sessions(folder: Path) -> dict:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    turns_ok = turns = 0
    sessions_ok = 0
    pref_tok = pref_ms = dec_tok = dec_ms = 0.0
    first_prefill = None
    for row in summary:
        sessions_ok += bool(row.get("success"))
        acc = row.get("per_turn_accuracy") or "0/0"
        a, b = acc.split("/")
        turns_ok += int(a)
        turns += int(b)
        path = folder / f"{row['task_id']}.json"
        if not path.is_file():
            continue
        session = json.loads(path.read_text(encoding="utf-8"))
        pref_ms += session.get("prefill_ms_total") or 0
        dec_ms += session.get("decode_ms_total") or 0
        for i, turn in enumerate(session.get("turns") or []):
            pref_tok += turn.get("tokens_reprocessed") or 0
            dec_tok += turn.get("completion_tokens") or 0
            if first_prefill is None and i == 0 and turn.get("prefill_ms") and turn.get("tokens_reprocessed"):
                first_prefill = turn["tokens_reprocessed"] / (turn["prefill_ms"] / 1000)
    n = len(summary)
    return {
        "sessions": n,
        "sessions_ok": sessions_ok,
        "session_pct": 100.0 * sessions_ok / n if n else None,
        "turns_ok": turns_ok,
        "turns": turns,
        "turn_pct": 100.0 * turns_ok / turns if turns else None,
        "prefill_tok_s": first_prefill,
        "decode_tok_s": (dec_tok / (dec_ms / 1000)) if dec_ms else None,
        "mean_prefill_tok_s": (pref_tok / (pref_ms / 1000)) if pref_ms else None,
    }


def load_device(folder: Path) -> dict:
    path = folder / "device.json"
    if not path.is_file():
        return {}
    device = json.loads(path.read_text(encoding="utf-8"))
    temps = []
    trace = folder / "device_trace.jsonl"
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind", "sample") == "sample" and row.get("temp_c") is not None:
                temps.append(row["temp_c"])
    return {
        "wall_h": (device.get("duration_s") or 0) / 3600 or None,
        "energy_kj": (device.get("energy_j") or 0) / 1000 or None,
        "peak_gib": (device.get("peak_memory_bytes") or 0) / 2**30 or None,
        "temp_c_avg": (sum(temps) / len(temps)) if temps else None,
        "throttled_during": device.get("throttled_during") or [],
    }


def load_known() -> list[dict]:
    rows = []
    for item in KNOWN:
        if not (item["sessions"] / "summary.json").is_file():
            continue
        row = {"id": item["id"], "label": item["label"], "source": "Pi 12-test"}
        row.update(score_sessions(item["sessions"]))
        row.update(load_device(item["history"]))
        rows.append(row)
    return rows


def load_iter5() -> list[dict]:
    status = ROOT / "results/pi_iter5/status.jsonl"
    if not status.is_file():
        return []
    rows = []
    for line in status.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        hist = ROOT / "results/baseline/history" / item["history"]
        sessions = hist / "test"
        if not (sessions / "summary.json").is_file():
            continue
        row = {
            "id": item["id"],
            "label": ITER_LABELS.get(item["id"], item["id"]),
            "source": "Pi 12-test",
        }
        row.update(score_sessions(sessions))
        row.update(load_device(hist))
        rows.append(row)
    return rows


def dominates(a: dict, b: dict, cost: str, higher_better: bool) -> bool:
    if a.get("turn_pct") is None or b.get("turn_pct") is None:
        return False
    if a.get(cost) is None or b.get(cost) is None:
        return False
    acc_ge = a["turn_pct"] >= b["turn_pct"]
    acc_gt = a["turn_pct"] > b["turn_pct"]
    if higher_better:
        cost_ge = a[cost] >= b[cost]
        cost_gt = a[cost] > b[cost]
    else:
        cost_ge = a[cost] <= b[cost]
        cost_gt = a[cost] < b[cost]
    return acc_ge and cost_ge and (acc_gt or cost_gt)


def pareto_front(rows: list[dict], cost: str, higher_better: bool) -> list[dict]:
    usable = [r for r in rows if r.get("turn_pct") is not None and r.get(cost) is not None]
    front = [p for p in usable if not any(dominates(q, p, cost, higher_better) for q in usable)]
    return sorted(front, key=lambda r: r[cost], reverse=higher_better)


def write_csv(rows: list[dict], path: Path) -> None:
    cols = [
        "id", "label", "session_pct", "turn_pct", "sessions_ok", "sessions",
        "turns_ok", "turns", "wall_h", "energy_kj", "peak_gib", "temp_c_avg",
        "throttled_during", "prefill_tok_s", "decode_tok_s", "source",
    ]
    fronts = {cost: {r["id"] for r in pareto_front(rows, cost, higher)} for cost, (_, higher) in COSTS.items()}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols + [f"front_{c}" for c in COSTS])
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k) for k in cols}
            flags = row.get("throttled_during") or []
            out["throttled_during"] = ",".join(flags) if flags else "none"
            for cost in COSTS:
                out[f"front_{cost}"] = row["id"] in fronts[cost]
            writer.writerow(out)


def plot(rows: list[dict], cost: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xlabel, higher_better = COSTS[cost]
    scored = [r for r in rows if r.get("turn_pct") is not None and r.get(cost) is not None]
    front = pareto_front(scored, cost, higher_better)
    on_front = {r["id"] for r in front}
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for row in scored:
        hit = row["id"] in on_front
        ax.scatter(
            row[cost], row["turn_pct"], s=70, zorder=3,
            color="#1f77b4" if hit else "#9aa0a6",
            marker="o" if hit else "x",
        )
        ax.annotate(row["label"], (row[cost], row["turn_pct"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    if len(front) >= 2:
        xs = [p[cost] for p in front]
        ys = [p["turn_pct"] for p in front]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        ax.plot([xs[i] for i in order], [ys[i] for i in order], color="#1f77b4", alpha=0.6, label="Pareto front")
        ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("12-test turn accuracy (%)")
    ax.set_ylim(0, 105)
    xs = [r[cost] for r in scored]
    if xs:
        lo, hi = min(xs), max(xs)
        pad = max((hi - lo) * 0.8, hi * 0.08, 0.05)
        ax.set_xlim(max(0, lo - pad), hi + pad)
    ax.set_title("Pi 12-test Pareto: turn accuracy vs " + xlabel.split(" (")[0].lower())
    fig.text(
        0.01, 0.01,
        "Accuracy and cost are from the same 12-task Pi exam. In-progress stacks are omitted.",
        fontsize=7, color="#555555", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bar(rows: list[dict], key: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ylabel, title = BARS[key]
    scored = [r for r in rows if r.get(key) is not None]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    labels = [r["label"] for r in scored]
    values = [r[key] for r in scored]
    ax.bar(range(len(scored)), values, color="#1f77b4")
    ax.set_xticks(range(len(scored)))
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Pi 12-test {title}")
    if values:
        lo, hi = min(values), max(values)
        pad = max((hi - lo) * 0.35, hi * 0.04, 0.05)
        ax.set_ylim(max(0, lo - pad), hi + pad)
    fig.text(
        0.01, 0.01,
        "Same 12-task Pi exam. In-progress stacks are omitted.",
        fontsize=7, color="#555555", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_throttle(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for i, flag in enumerate(THROTTLE_FLAGS):
        heights = [1 if flag in (r.get("throttled_during") or []) else 0 for r in rows]
        ax.bar(x + (i - 1) * width, heights, width, label=flag.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Flag seen during the 12-test (1 = yes)")
    ax.set_ylim(0, 1.35)
    ax.set_title("Pi 12-test throttle flags")
    ax.legend(fontsize=8)
    fig.text(
        0.01, 0.01,
        "Throttle is categorical. A missing bar means that flag did not fire.",
        fontsize=7, color="#555555", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    rows = load_known() + load_iter5()
    # Keep the later rerun if the same stack appears twice.
    by_id = {}
    for row in rows:
        by_id[row["id"]] = row
    rows = list(by_id.values())
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(rows, OUT / "pareto_12test.csv")
    (OUT / "pareto_12test.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"{'stack':42} {'sess':>6} {'turn':>6} {'h':>6} {'kJ':>7} {'GiB':>5} {'dec':>5}")
    for row in rows:
        print(
            f"{row['label'][:42]:42} {row['session_pct']:6.1f} {row['turn_pct']:6.1f} "
            f"{row['wall_h'] or 0:6.2f} {row['energy_kj'] or 0:7.1f} {row['peak_gib'] or 0:5.2f} "
            f"{row['decode_tok_s'] or 0:5.2f}"
        )
    for cost, (_, higher) in COSTS.items():
        front = [r["label"] for r in pareto_front(rows, cost, higher)]
        print(f"front ({cost}): {front}")
        plot(rows, cost, OUT / f"pareto_{cost}.png")
    for key in BARS:
        plot_bar(rows, key, OUT / f"bar_{key}.png")
    plot_throttle(rows, OUT / "bar_throttle.png")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
