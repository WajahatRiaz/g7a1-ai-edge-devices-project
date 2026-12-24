#!/usr/bin/env python3
"""Correlation between generated length and energy per turn.

The Pi 12-test logs do not store a Joulescope reading per response. Each turn
does store wall time and completion tokens. Device traces store power every 2 s.
This script slices the power trace by cumulative turn wall time and reports the
Pearson correlation between completion tokens and turn energy, matching the
layout of Husom et al., Fig. 4.

  python scripts/corr_length_energy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs/plots"

from paper_plot_style import (  # noqa: E402
    ACCENT,
    FONT_PT,
    FULL_W,
    INK,
    SECONDARY,
    apply_rc,
    save_fig,
    short_label,
)

RUNS = [
    ("Q8 + prompt cache", ROOT / "results/baseline/history/2026-12-19T23-20-58Z", ROOT / "results/baseline/history/2026-12-19T23-20-58Z/test"),
    ("Fine-tuned Q4 + checker (22 Dec)", ROOT / "results/baseline/history/2026-12-22T13-16-51.802931Z", ROOT / "results/checker_r4_pi_test/ft_q4_checker_nudge/seed-1/test"),
    ("Q4 imatrix + cache + filter", ROOT / "results/baseline/history/2026-12-23T15-51-26.253679Z", ROOT / "results/baseline/history/2026-12-23T15-51-26.253679Z/test"),
    ("Q4 imatrix + cache + filter + checker", ROOT / "results/baseline/history/2026-12-23T19-59-25.352642Z", ROOT / "results/baseline/history/2026-12-23T19-59-25.352642Z/test"),
]


def short_task(task_id: str) -> str:
    return (
        task_id.replace("multi_turn_long_context_", "")
        .replace("long_extra_01_early_price", "extra_01")
        .replace("long_extra_02_early_order_id", "extra_02")
    )


def load_power(history: Path) -> list[tuple[float, float]]:
    points = []
    for line in (history / "device_trace.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind", "sample") != "sample":
            continue
        if row.get("power_w") is None or row.get("t_s") is None:
            continue
        points.append((float(row["t_s"]), float(row["power_w"])))
    return points


def energy_between(points: list[tuple[float, float]], t0: float, t1: float) -> float:
    if t1 <= t0 or len(points) < 2:
        return 0.0
    energy = 0.0
    for (a, pa), (b, pb) in zip(points, points[1:]):
        lo, hi = max(a, t0), min(b, t1)
        if hi <= lo or b <= a:
            continue

        def power_at(t: float) -> float:
            return pa + (pb - pa) * (t - a) / (b - a)

        energy += 0.5 * (power_at(lo) + power_at(hi)) * (hi - lo)
    return energy


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def turns_for_run(history: Path, sessions: Path) -> tuple[list[str], list[dict]]:
    summary = json.loads((sessions / "summary.json").read_text(encoding="utf-8"))
    points = load_power(history)
    if len(points) < 2:
        raise SystemExit(f"no power samples in {history}")
    trace_end = points[-1][0]
    raw = []
    for row in summary:
        session = json.loads((sessions / f"{row['task_id']}.json").read_text(encoding="utf-8"))
        for turn in session.get("turns") or []:
            raw.append(
                {
                    "task": short_task(row["task_id"]),
                    "tokens": float(turn.get("completion_tokens") or 0),
                    "wall_s": float(turn.get("wall_ms") or 0) / 1000.0,
                }
            )
    wall_sum = sum(item["wall_s"] for item in raw)
    scale = trace_end / wall_sum if wall_sum else 1.0
    t = 0.0
    for item in raw:
        dt = item["wall_s"] * scale
        item["energy_j"] = energy_between(points, t, t + dt)
        t += dt
    tasks = []
    for item in raw:
        if item["task"] not in tasks:
            tasks.append(item["task"])
    return tasks, raw


def matrix(runs: list[tuple[str, list[str], list[dict]]]) -> tuple[list[str], list[str], np.ndarray]:
    tasks = runs[0][1]
    labels = [name for name, _, _ in runs]
    cols = tasks + ["Average"]
    grid = np.full((len(runs), len(cols)), np.nan)
    for i, (_, _, turns) in enumerate(runs):
        for j, task in enumerate(tasks):
            subset = [t for t in turns if t["task"] == task]
            grid[i, j] = pearson([t["tokens"] for t in subset], [t["energy_j"] for t in subset]) or np.nan
        grid[i, -1] = pearson([t["tokens"] for t in turns], [t["energy_j"] for t in turns]) or np.nan
    return labels, cols, grid


def plot(labels: list[str], cols: list[str], grid: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_rc()

    apply_rc()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("canvas_r", ["#F4F4F5", ACCENT])
    fig, ax = plt.subplots(figsize=(FULL_W, 2.65), layout="constrained")
    image = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    tick = ["e1" if c == "extra_01" else "e2" if c == "extra_02" else "avg" if c == "Average" else c for c in cols]
    ax.set_xticklabels(tick, fontsize=FONT_PT)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([short_label(label) for label in labels], fontsize=FONT_PT)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid[i, j]
            text = "—" if np.isnan(value) else f"{value:.2f}"
            color = INK if (np.isnan(value) or value < 0.72) else "#FFFFFF"
            ax.text(j, i, text, ha="center", va="center", fontsize=FONT_PT, color=color)
    ax.set_xlabel("Held-out task")
    ax.set_ylabel("Pi 12-test stack")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=FONT_PT, colors=INK)
    cbar.set_label("Pearson r", color=INK, fontsize=FONT_PT)
    save_fig(fig, path)
    plt.close(fig)


def main() -> None:
    packed = []
    for label, history, sessions in RUNS:
        if not (sessions / "summary.json").is_file() or not (history / "device_trace.jsonl").is_file():
            print(f"skip {label}: missing sessions or trace")
            continue
        tasks, turns = turns_for_run(history, sessions)
        packed.append((label, tasks, turns))
        r = pearson([t["tokens"] for t in turns], [t["energy_j"] for t in turns])
        print(f"{label}: turns={len(turns)} r={r:.3f}" if r is not None else f"{label}: no r")
    if not packed:
        raise SystemExit("no finished runs")
    labels, cols, grid = matrix(packed)
    OUT.mkdir(parents=True, exist_ok=True)
    plot(labels, cols, grid, OUT / "corr_length_energy.png")
    payload = {
        "rows": labels,
        "columns": cols,
        "pearson_r": [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in grid],
    }
    (OUT / "corr_length_energy.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'corr_length_energy.png'}")


if __name__ == "__main__":
    main()
