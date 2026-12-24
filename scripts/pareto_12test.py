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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs/plots"

from paper_plot_style import (  # noqa: E402
    ACCENT,
    COL_W,
    DROP,
    FILL,
    FONT_PT,
    FULL_W,
    INK,
    KEEP,
    NEUTRAL,
    apply_rc,
    save_fig,
    short_label,
    style_axes,
)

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


LABEL_OFFSET = {
    "wall_h": {
        "q8_prompt_cache": (8, -12),
        "ft_q4_checker_prev": (8, 10),
        "q4_imatrix_filter": (8, -12),
        "q4_imatrix_checker": (-8, 12),
    },
    "energy_kj": {
        "q8_prompt_cache": (8, -12),
        "ft_q4_checker_prev": (8, 10),
        "q4_imatrix_filter": (8, -12),
        "q4_imatrix_checker": (-8, 12),
    },
    "peak_gib": {
        "q8_prompt_cache": (8, 10),
        "ft_q4_checker_prev": (8, 10),
        "q4_imatrix_filter": (-8, -14),
        "q4_imatrix_checker": (8, -14),
    },
    "temp_c_avg": {
        "q8_prompt_cache": (8, -12),
        "ft_q4_checker_prev": (8, 10),
        "q4_imatrix_filter": (8, -12),
        "q4_imatrix_checker": (10, -12),
    },
    "decode_tok_s": {
        "q8_prompt_cache": (8, -12),
        "ft_q4_checker_prev": (8, 10),
        "q4_imatrix_filter": (8, -12),
        "q4_imatrix_checker": (-8, 12),
    },
}


def draw_pareto(ax, rows: list[dict], cost: str) -> None:
    xlabel, higher_better = COSTS[cost]
    scored = [r for r in rows if r.get("turn_pct") is not None and r.get(cost) is not None]
    front = pareto_front(scored, cost, higher_better)
    on_front = {r["id"] for r in front}
    if len(front) >= 2:
        xs = [p[cost] for p in front]
        ys = [p["turn_pct"] for p in front]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        ax.plot(
            [xs[i] for i in order],
            [ys[i] for i in order],
            color=ACCENT,
            linewidth=1.4,
            zorder=2,
        )
    offsets = LABEL_OFFSET.get(cost, {})
    for row in scored:
        hit = row["id"] in on_front
        ax.scatter(
            row[cost],
            row["turn_pct"],
            s=42 if hit else 28,
            zorder=3,
            facecolor=ACCENT if hit else FILL,
            edgecolor=ACCENT if hit else NEUTRAL,
            linewidth=1.1,
        )
        dx, dy = offsets.get(row["id"], (8, 8))
        ax.annotate(
            short_label(row["label"]),
            (row[cost], row["turn_pct"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="left" if dx >= 0 else "right",
            va="center",
            fontsize=FONT_PT,
            color=INK,
            clip_on=False,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Turn accuracy (%)")
    ys = [r["turn_pct"] for r in scored]
    if ys:
        ax.set_ylim(min(ys) - 12, max(ys) + 12)
    xs = [r[cost] for r in scored]
    if xs:
        lo, hi = min(xs), max(xs)
        pad = max((hi - lo) * 0.55, hi * 0.08, 0.12)
        ax.set_xlim(lo - pad, hi + pad)
    style_axes(ax, grid="both")


def plot(rows: list[dict], cost: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, ax = plt.subplots(figsize=(COL_W, 2.7), layout="constrained")
    draw_pareto(ax, rows, cost)
    save_fig(fig, path)
    plt.close(fig)


def bar_colors(rows: list[dict]) -> list[str]:
    colors = []
    for row in rows:
        if row["id"] == "q8_prompt_cache":
            colors.append(KEEP)
        elif row["id"] == "ft_q4_checker_prev":
            colors.append(ACCENT)
        else:
            colors.append(NEUTRAL)
    return colors


def draw_bar(ax, rows: list[dict], key: str, *, show_labels: bool = True) -> None:
    ylabel, title = BARS[key]
    scored = [r for r in rows if r.get(key) is not None]
    labels = [short_label(r["label"]) for r in scored]
    values = [r[key] for r in scored]
    y = list(range(len(scored)))[::-1]
    ax.barh(y, values, color=bar_colors(scored), height=0.62, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [])
    ax.set_xlabel(ylabel)
    ax.set_title(title, loc="left", color=INK, pad=6)
    if values:
        hi = max(values)
        ax.set_xlim(0, hi * 1.32)
        for yi, value in zip(y, values):
            ax.text(value + hi * 0.02, yi, f"{value:.2f}" if value < 10 else f"{value:.1f}",
                    va="center", ha="left", fontsize=FONT_PT, color=INK)
    style_axes(ax, grid="x")


def plot_bar(rows: list[dict], key: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, ax = plt.subplots(figsize=(COL_W, 2.5), layout="constrained")
    draw_bar(ax, rows, key)
    save_fig(fig, path)
    plt.close(fig)


def draw_throttle(ax, rows: list[dict], *, show_labels: bool = True) -> None:
    labels = [short_label(r["label"]) for r in rows]
    y = list(range(len(rows)))[::-1]
    flag_colors = {
        "soft_temp_limit": ACCENT,
        "freq_capped": NEUTRAL,
        "throttled": DROP,
    }
    for i, row in enumerate(rows):
        flags = set(row.get("throttled_during") or [])
        for j, flag in enumerate(THROTTLE_FLAGS):
            on = flag in flags
            ax.scatter(
                j,
                y[i],
                s=70,
                facecolor=flag_colors[flag] if on else FILL,
                edgecolor=flag_colors[flag] if on else NEUTRAL,
                linewidth=1.0,
                zorder=3,
            )
    ax.set_xticks(range(len(THROTTLE_FLAGS)))
    ax.set_xticklabels(["soft temp", "freq cap", "throttled"], rotation=20, ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title("Throttle", loc="left", color=INK, pad=6)
    style_axes(ax, grid="")


def plot_throttle(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, ax = plt.subplots(figsize=(COL_W, 2.5), layout="constrained")
    draw_throttle(ax, rows)
    save_fig(fig, path)
    plt.close(fig)


def plot_merged_pareto(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, axes = plt.subplots(3, 2, figsize=(FULL_W, 7.05), layout="constrained")
    for ax, cost in zip(axes.ravel(), COSTS):
        draw_pareto(ax, rows, cost)
    legend = axes.ravel()[-1]
    legend.axis("off")
    legend.scatter([0.12], [0.62], s=48, facecolor=ACCENT, edgecolor=ACCENT)
    legend.scatter([0.12], [0.42], s=32, facecolor=FILL, edgecolor=NEUTRAL, linewidth=1.1)
    legend.plot([0.08, 0.16], [0.22, 0.22], color=ACCENT, linewidth=1.4)
    legend.text(0.22, 0.62, "On the Pareto front", va="center", fontsize=FONT_PT, color=INK)
    legend.text(0.22, 0.42, "Off the front", va="center", fontsize=FONT_PT, color=INK)
    legend.text(0.22, 0.22, "Pareto front", va="center", fontsize=FONT_PT, color=INK)
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    save_fig(fig, path)
    plt.close(fig)


def plot_merged_bars(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.35), layout="constrained")
    for i, key in enumerate(BARS):
        draw_bar(axes.ravel()[i], rows, key, show_labels=(i % 3 == 0))
    draw_throttle(axes.ravel()[4], rows, show_labels=True)
    legend = axes.ravel()[5]
    legend.axis("off")
    items = [
        (KEEP, "Q8 + cache, serving stack"),
        (ACCENT, "FT Q4 + checker, accuracy leader"),
        (NEUTRAL, "Other finished stacks"),
        (DROP, "Throttle flag fired"),
    ]
    for i, (color, text) in enumerate(items):
        y = 0.78 - i * 0.18
        legend.barh([y], [0.12], left=0.04, height=0.08, color=color)
        legend.text(0.22, y, text, va="center", fontsize=FONT_PT, color=INK)
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    save_fig(fig, path)
    plt.close(fig)


WEEK2 = [
    ("BF16 baseline", 12.6, 311, "base"),
    ("BF16 + cache", 2.0, 44, "keep"),
    ("FP16", 1.38, 37, "keep"),
    ("Q8", 1.03, 30, "keep"),
    ("KV q8_0", 12.7, 313, "drop"),
    ("Q8 + cache", 0.52, 11, "serve"),
]


def plot_week2(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    apply_rc()
    colors = {"base": NEUTRAL, "keep": ACCENT, "drop": DROP, "serve": KEEP}
    labels = [row[0] for row in WEEK2]
    times = [row[1] for row in WEEK2]
    energies = [row[2] for row in WEEK2]
    tones = [colors[row[3]] for row in WEEK2]
    x = list(range(len(WEEK2)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(FULL_W, 3.45), layout="constrained")
    ax2 = ax.twinx()
    time_x = [i - width / 2 for i in x]
    energy_x = [i + width / 2 for i in x]
    ax.bar(time_x, times, width, color=tones, zorder=2)
    ax2.bar(
        energy_x,
        energies,
        width,
        color=tones,
        alpha=0.45,
        edgecolor=tones,
        linewidth=0.8,
        hatch="///",
        zorder=2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wall time (h)")
    ax2.set_ylabel("Energy (kJ)")
    ax.set_ylim(0, max(times) * 1.28)
    ax2.set_ylim(0, max(energies) * 1.28)
    for xi, value in zip(time_x, times):
        text = f"{value:.2f}" if value < 10 else f"{value:.1f}"
        ax.text(xi, value + max(times) * 0.03, text, ha="center", va="bottom", fontsize=FONT_PT, color=INK)
    for xi, value in zip(energy_x, energies):
        text = f"{value:.0f}" if value >= 20 else f"{value:.1f}"
        ax2.text(xi, value + max(energies) * 0.03, text, ha="center", va="bottom", fontsize=FONT_PT, color=INK)
    style_axes(ax, grid="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#E4E4E7")
    ax2.tick_params(length=0, pad=3, labelsize=FONT_PT, colors=INK)
    ax.legend(
        handles=[
            Patch(facecolor=NEUTRAL, edgecolor=NEUTRAL, label="Wall time"),
            Patch(facecolor=NEUTRAL, edgecolor=NEUTRAL, alpha=0.45, hatch="///", label="Energy"),
        ],
        loc="upper left",
        frameon=False,
    )
    save_fig(fig, path)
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
    plot_merged_pareto(rows, OUT / "pareto_12test.png")
    plot_merged_bars(rows, OUT / "bar_12test.png")
    plot_week2(OUT / "bar_week2.png")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
