#!/usr/bin/env python3
"""Distribution of energy per generated token.

Husom et al. 2025, Fig. 2 is a box plot of joules per token for every model,
with all datasets pooled. This script builds the same view for the finished
Pi 12-tests. Each point is one turn: reconstructed turn energy divided by
that turn's completion tokens.

  python scripts/energy_per_token.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from corr_length_energy import RUNS, turns_for_run  # noqa: E402
from paper_plot_style import (  # noqa: E402
    ACCENT,
    ACCENT_SOFT,
    COL_W,
    INK,
    NEUTRAL,
    apply_rc,
    save_fig,
    short_label,
    style_axes,
)

OUT = ROOT / "docs/plots"


def box_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    q1, median, q3 = (float(v) for v in np.percentile(arr, [25, 50, 75]))
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    inside = arr[(arr >= low_fence) & (arr <= high_fence)]
    whisker_low = float(inside.min()) if len(inside) else float(arr.min())
    whisker_high = float(inside.max()) if len(inside) else float(arr.max())
    outliers = [round(float(v), 3) for v in arr if v < whisker_low or v > whisker_high]
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std(ddof=1)), 3) if len(arr) > 1 else 0.0,
        "min": round(float(arr.min()), 3),
        "q1": round(q1, 3),
        "median": round(median, 3),
        "q3": round(q3, 3),
        "max": round(float(arr.max()), 3),
        "whisker_low": round(whisker_low, 3),
        "whisker_high": round(whisker_high, 3),
        "outliers": outliers,
        "values": [round(float(v), 3) for v in arr],
    }


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()
    fig, ax = plt.subplots(figsize=(COL_W, 2.85), layout="constrained")
    data = [row["values"] for row in rows]
    labels = [short_label(row["label"]) for row in rows]
    bp = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        medianprops={"color": INK, "linewidth": 1.3},
        whiskerprops={"color": NEUTRAL, "linewidth": 0.9},
        capprops={"color": NEUTRAL, "linewidth": 0.9},
        flierprops={
            "marker": "o",
            "markersize": 3.2,
            "markerfacecolor": NEUTRAL,
            "markeredgecolor": NEUTRAL,
            "alpha": 0.7,
        },
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(ACCENT_SOFT)
        patch.set_edgecolor(ACCENT)
        patch.set_linewidth(1.0)
    ax.set_yscale("log")
    ax.set_ylabel("Energy per generated token (J/token)")
    ax.set_xlabel("Pi 12-test stack")
    ax.tick_params(axis="x", labelrotation=18)
    style_axes(ax, grid="y")
    save_fig(fig, path)
    plt.close(fig)


def main() -> None:
    rows = []
    for label, history, sessions in RUNS:
        if not (sessions / "summary.json").is_file() or not (history / "device_trace.jsonl").is_file():
            print(f"skip {label}: missing sessions or trace")
            continue
        _, turns = turns_for_run(history, sessions)
        values = [t["energy_j"] / t["tokens"] for t in turns if t["tokens"] > 0]
        stats = box_stats(values)
        total_j = sum(t["energy_j"] for t in turns)
        total_tok = sum(t["tokens"] for t in turns)
        stats["label"] = label
        stats["exam_j_per_token"] = round(total_j / total_tok, 3) if total_tok else None
        rows.append(stats)
        print(
            f"{label}: n={stats['n']} median={stats['median']:.2f} "
            f"mean={stats['mean']:.2f}±{stats['std']:.2f} exam={stats['exam_j_per_token']:.2f}"
        )
    if not rows:
        raise SystemExit("no finished runs")
    OUT.mkdir(parents=True, exist_ok=True)
    plot(rows, OUT / "energy_per_token.png")
    payload = {
        "unit": "J/token",
        "definition": "turn energy reconstructed from the power trace, divided by completion tokens",
        "stacks": [{k: v for k, v in row.items() if k != "values"} | {"values": row["values"]} for row in rows],
    }
    (OUT / "energy_per_token.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'energy_per_token.png'}")


if __name__ == "__main__":
    main()
