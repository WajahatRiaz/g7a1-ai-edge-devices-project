"""Sessions that stop early keep the score of the turns they finished."""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_local_tasks  # noqa: E402

RUN = ROOT / "docs/data/local_tasks/runs/free_short/seed-1/test/multi_turn_long_context_118.json"


def test_finished_turns_survive_an_error():
    task = next(t for t in map(json.loads, (ROOT / "data/tasks/test.jsonl").read_text().splitlines())
                if t["id"] == "multi_turn_long_context_118")
    full = json.loads(RUN.read_text(encoding="utf-8"))
    expected = [t["ok"] for t in full["scores"]["turns"]]
    assert expected.count(True) >= 2

    stopped = copy.deepcopy(full)
    stopped.update(error="context full", scores=None)
    # Keep turns 0 and 1, then one request of turn 2 whose follow-up failed.
    stopped["turns"] = [t for t in full["turns"] if t["turn_index"] < 2]
    stopped["turns"].append(next(t for t in full["turns"] if t["turn_index"] == 2 and t["n_tool_calls"]))
    assert [t["ok"] for t in run_local_tasks.finished_scores(stopped, task)] == expected[:2]

    stats = run_local_tasks.seed_stats([stopped])
    assert stats["turn_accuracy"] == expected[:2].count(True) / len(expected)
    assert stats["session_success"] == 0
