"""Tests for the offline scorer and the dashboard export of accuracy."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from test_harness_logging import load_task, replies_for, run

ROOT = Path(__file__).resolve().parents[1]


def run_scorer(*paths: Path, out: Path) -> list[dict]:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/score_sessions.py"), *map(str, paths), "--out", str(out)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": ":".join(sys.path)},
    )
    assert proc.returncode == 0, proc.stderr
    with open(out, encoding="utf-8") as f:
        return {row["file"].split("/")[-1]: row for row in json.load(f)}


def test_score_sessions_handles_good_old_errored_and_broken_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    task = load_task("multi_turn_long_context_118")
    good = run(task, replies_for(task["ground_truth"]), logs)
    # Old-format log: no tool_calls per request.
    old = dict(good, turns=[{k: v for k, v in t.items() if k != "tool_calls"} for t in good["turns"]])
    (logs / "old.json").write_text(json.dumps(old))
    (logs / "errored.json").write_text(json.dumps(dict(good, error="timeout")))
    (logs / "empty.json").write_text(json.dumps(dict(good, turns=[])))
    (logs / "broken.json").write_text("{not json")

    rows = run_scorer(logs, out=tmp_path / "acc.json")
    assert rows["multi_turn_long_context_118.json"]["status"] == "scored"
    assert rows["multi_turn_long_context_118.json"]["scores"]["session_success"] is True
    assert "old harness" in rows["old.json"]["status"]
    assert "session error" in rows["errored.json"]["status"]
    assert "no turns" in rows["empty.json"]["status"]
    assert rows["broken.json"]["status"].startswith("unreadable")


def test_export_dashboard_carries_accuracy_and_tolerates_old_logs(tmp_path):
    spec = importlib.util.spec_from_file_location("export_dashboard", ROOT / "scripts/export_dashboard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    task = load_task("multi_turn_long_context_118")
    new_log = run(task, replies_for(task["ground_truth"]), tmp_path)
    session = module.session_from_payload(new_log, "test")
    assert session["success"] is True
    assert session["accuracy"]["turns_ok"] == 5
    assert session["long_context"] is False

    old_session = module.session_from_payload({"task_id": "x", "success": None, "turns": []}, "test")
    assert old_session["accuracy"] is None and old_session["success"] is None
