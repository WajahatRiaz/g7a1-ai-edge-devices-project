"""End-to-end harness test with a scripted stand-in for llama-server.

The fake client replays a fixed list of tool calls, so the test checks the
whole loop: parse calls, run the BFCL backends, log metrics, score accuracy,
and write the session log. No model or Pi is needed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from a1_agent.harness import AgentHarness, write_session_log

ROOT = Path(__file__).resolve().parents[1]


def load_task(task_id: str) -> dict:
    with open(ROOT / "data/tasks/test.jsonl", encoding="utf-8") as f:
        for line in f:
            task = json.loads(line)
            if task["id"] == task_id:
                return task
    raise KeyError(task_id)


def to_openai_call(call: str, index: int) -> dict:
    node = ast.parse(call, mode="eval").body
    args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": node.func.id, "arguments": json.dumps(args)},
    }


class ScriptedClient:
    """Answers each request with the next scripted reply."""

    cache_prompt = True

    def __init__(self, replies: list[list[str]]):
        self.replies = list(replies)
        self.requests = 0

    def chat(self, messages, *, tools=None, tool_choice=None):
        calls = self.replies.pop(0)
        self.requests += 1
        message = {"role": "assistant", "content": "" if calls else "Done."}
        if calls:
            message["tool_calls"] = [to_openai_call(c, i) for i, c in enumerate(calls)]
        return {
            "message": message,
            "usage": {"prompt_tokens": 1000 + 10 * self.requests, "completion_tokens": 20},
            "timings": {
                "prompt_n": 10,
                "cache_n": 990 + 10 * self.requests,
                "prompt_ms": 5.0,
                "predicted_ms": 7.0,
            },
            "wall_s": 0.02,
        }


def replies_for(ground_truth: list[list[str]]) -> list[list[str]]:
    """Per user turn: one request with the calls, then one plain-text reply."""
    replies: list[list[str]] = []
    for calls in ground_truth:
        replies.append(list(calls))
        replies.append([])
    return replies


def run(task: dict, replies: list[list[str]], tmp_path: Path) -> dict:
    harness = AgentHarness(
        ScriptedClient(replies),
        ["TradingBot", "MessageAPI"],
        long_context=False,
    )
    result = harness.run_task(task)
    path = tmp_path / f"{task['id']}.json"
    write_session_log(result, path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_correct_session_is_logged_and_scored(tmp_path):
    task = load_task("multi_turn_long_context_118")
    log = run(task, replies_for(task["ground_truth"]), tmp_path)

    assert log["error"] is None
    assert log["success"] is True  # from BFCL scoring, no longer null
    assert log["long_context"] is False
    assert log["scores"]["turns_ok"] == 5
    first = log["turns"][0]
    # Cached and reprocessed tokens come from the server's timings.
    assert first["tokens_reprocessed"] == 10
    assert first["tokens_cached"] == 1000
    assert first["tool_calls"] == [{"name": "get_watchlist", "arguments": {}}]


def test_skipped_step_shows_up_as_failed_turn(tmp_path):
    task = load_task("multi_turn_long_context_118")
    gt = [list(c) for c in task["ground_truth"]]
    gt[2] = [c for c in gt[2] if not c.startswith("get_stock_info")]
    log = run(task, replies_for(gt), tmp_path)

    assert log["success"] is False
    assert log["scores"]["first_failed_turn"] == 2
    assert log["scores"]["turns_ok"] == 4
    # Call validity alone would still say every call was fine.
    assert all(v["ok"] for t in log["turns"] for v in t["call_validity"])


def test_session_with_messageapi_is_scored(tmp_path):
    task = load_task("multi_turn_long_context_145")
    log = run(task, replies_for(task["ground_truth"]), tmp_path)
    assert log["success"] is True
    assert log["scores"]["turns_ok"] == log["scores"]["turns_total"] == 5


def test_rerun_of_same_task_starts_from_initial_state(tmp_path):
    """Backends are cached by name inside BFCL; a rerun must not inherit state."""
    task = load_task("multi_turn_long_context_118")
    harness = AgentHarness(
        ScriptedClient(replies_for(task["ground_truth"]) * 2),
        ["TradingBot", "MessageAPI"],
        long_context=False,
    )
    first = harness.run_task(task)
    second = harness.run_task(task)
    watchlists = []
    for result in (first, second):
        tool_messages = [m for m in result.messages if m["role"] == "tool"]
        watchlists.append(tool_messages[0]["content"])
    assert "NVDA" in watchlists[0]
    assert watchlists[1] == watchlists[0]
    assert first.success is True and second.success is True
