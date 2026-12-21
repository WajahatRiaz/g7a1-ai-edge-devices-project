"""Time to the first tool call and first request length are separate fields."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from a1_agent.harness import SessionResult, TurnMetrics, write_session_log


def turn(**values):
    base = {name: None for name in TurnMetrics.__dataclass_fields__}
    return TurnMetrics(**{**base, "call_validity": [], "tool_calls": [], **values})


def test_first_call_and_first_request_are_both_saved(tmp_path):
    result = SessionResult(
        task_id="t", success=True, messages=[],
        turns=[
            turn(wall_ms=100.0, elapsed_ms=100.0, n_tool_calls=0, prefill_ms=60.0, decode_ms=40.0),
            turn(wall_ms=50.0, elapsed_ms=170.0, n_tool_calls=1, prefill_ms=20.0, decode_ms=30.0),
        ],
    )
    path = tmp_path / "t.json"
    write_session_log(result, path)
    log = json.loads(path.read_text())
    assert log["first_call_ms"] == 170.0
    assert log["first_request_ms"] == 100.0
    assert log["session_wall_ms"] == 150.0
    assert (log["prefill_ms_total"], log["decode_ms_total"]) == (80.0, 70.0)
