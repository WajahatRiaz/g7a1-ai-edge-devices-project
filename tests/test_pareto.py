"""Tests for scripts/pareto.py (no matplotlib needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pareto", ROOT / "scripts/pareto.py")
pareto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pareto)

TASK = "multi_turn_long_context_118"


def run(run_id, config, *, task=TASK, wall_ms=None, start="2026-12-01T10:00:00+00:00",
        end="2026-12-01T10:30:00+00:00", acc=None, kind="held_out", energy=1000.0, rss=2**30):
    session = {"task_id": task, "wall_ms": wall_ms}
    if acc is not None:
        session["accuracy"] = {"turns_ok": acc[0], "turns_total": acc[1], "session_success": acc[0] == acc[1]}
    return {
        "id": run_id, "kind": kind, "exit_code": 0, "started_at": start, "ended_at": end,
        "stack": {"config_name": config, "weights": "Q8_0"},
        "sessions": [session],
        "device": {"energy_j": energy, "peak_memory_bytes": rss, "interval_s": 2.0},
    }


def test_front_keeps_only_non_dominated_points():
    pts = [
        {"config": "fast_bad", "wall_min": 5, "accuracy": 0.2},
        {"config": "slow_good", "wall_min": 50, "accuracy": 0.9},
        {"config": "dominated", "wall_min": 60, "accuracy": 0.5},
        {"config": "tie_cost_worse", "wall_min": 5, "accuracy": 0.1},
        {"config": "no_acc", "wall_min": 1, "accuracy": None},
    ]
    front = [p["config"] for p in pareto.pareto_front(pts, "wall_min")]
    assert front == ["fast_bad", "slow_good"]


def test_identical_points_both_stay_on_front():
    pts = [{"config": c, "wall_min": 10, "accuracy": 0.4} for c in ("a", "b")]
    assert {p["config"] for p in pareto.pareto_front(pts, "wall_min")} == {"a", "b"}


def test_load_stacks_uses_wall_ms_then_timestamps_and_latest_run():
    dash = {"runs": [
        run("2026-12-01T10-00", "q8", acc=(2, 5)),                     # 30 min from timestamps
        run("2026-12-02T10-00", "q8", wall_ms=12 * 60_000, acc=(4, 5)),  # later run wins, wall_ms wins
        run("2026-12-01T11-00", "bf16"),                                # no accuracy
        run("2026-12-01T12-00", "other_task", task="long_extra_01"),    # other task ignored
        run("2026-12-01T13-00", "sweep_only", kind="sweep"),            # sweeps ignored
    ]}
    stacks = pareto.load_stacks(dash, TASK)
    assert set(stacks) == {"q8", "bf16"}
    assert stacks["q8"]["wall_min"] == 12 and stacks["q8"]["accuracy"] == 0.8
    assert stacks["bf16"]["wall_min"] == 30 and stacks["bf16"]["accuracy"] is None
    assert stacks["q8"]["energy_kj"] == 1.0 and stacks["q8"]["peak_gib"] == 1.0


def test_split_accuracy_pools_turns_over_scored_logs(tmp_path):
    test = tmp_path / "test"
    test.mkdir()
    (test / "a.json").write_text(json.dumps({"scores": {"turns_ok": 5, "turns_total": 5, "session_success": True}}))
    (test / "b.json").write_text(json.dumps({"scores": {"turns_ok": 1, "turns_total": 4, "session_success": False}}))
    (test / "c.json").write_text(json.dumps({"scores": None, "error": "overflow"}))
    (test / "summary.json").write_text("[]")
    acc = pareto.load_split_accuracy(tmp_path)
    assert acc["accuracy"] == 6 / 9 and acc["sessions"] == "1/2"


def test_csv_marks_front_rows(tmp_path):
    rows = [
        {"config": "a", "wall_min": 5, "energy_kj": 2, "peak_gib": 4, "accuracy": 0.4},
        {"config": "b", "wall_min": 9, "energy_kj": 9, "peak_gib": 5, "accuracy": 0.2},
    ]
    pareto.write_table(rows, tmp_path / "p.csv")
    text = (tmp_path / "p.csv").read_text()
    assert "front_wall_min" in text
    lines = text.strip().splitlines()[1:]
    assert lines[0].endswith("True,True,True") and lines[1].endswith("False,False,False")


def test_split_accuracy_replaces_held_out_for_all_stacks(tmp_path, monkeypatch):
    dash = tmp_path / "dash.json"
    dash.write_text(json.dumps({"runs": [run("r1", "q8", acc=(2, 5)), run("r2", "kv", acc=(2, 5))]}))
    split = tmp_path / "q8" / "test"
    split.mkdir(parents=True)
    (split / "a.json").write_text(json.dumps({"scores": {"turns_ok": 7, "turns_total": 10, "session_success": False}}))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["pareto.py", "--dashboard", str(dash), "--out", str(out), "--no-plots",
                                     "--accuracy", f"q8={tmp_path / 'q8'}"])
    pareto.main()
    rows = {r.split(",")[0]: r for r in (out / "pareto.csv").read_text().splitlines()[1:]}
    assert ",0.7," in rows["q8"] and "split" in rows["q8"]
    assert rows["kv"].split(",")[2] == ""  # held-out accuracy dropped when a split is given


def test_host_accuracy_file_maps_yaml_names():
    acc = pareto.load_host_accuracy(ROOT / "docs/data/host_accuracy/colab_t4_2026-12-18.json")
    assert acc["week2_q8_prompt_cache"]["accuracy"] == 0.7
    assert acc["baseline_bf16_stateless"]["accuracy"] == 0.58
    assert acc["week2_q8_prompt_cache"]["sessions"] == "5/12"
