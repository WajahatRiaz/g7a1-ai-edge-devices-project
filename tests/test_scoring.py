"""Tests for accuracy scoring against BFCL ground truth.

Run from the repo root:  .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from a1_agent.backends import format_python_call
from a1_agent.scoring import decode_turns, match_calls, score_session

ROOT = Path(__file__).resolve().parents[1]


def load_task(task_id: str) -> dict:
    with open(ROOT / "data/tasks/test.jsonl", encoding="utf-8") as f:
        for line in f:
            task = json.loads(line)
            if task["id"] == task_id:
                return task
    raise KeyError(task_id)


TASK_118 = "multi_turn_long_context_118"


def ground_truth_as_decoded(task: dict) -> list[list[list[str]]]:
    """One step per turn holding exactly the ground-truth calls."""
    return [[list(calls)] if calls else [] for calls in task["ground_truth"]]


# --- format_python_call -------------------------------------------------------


def test_format_python_call_writes_python_literals():
    call = format_python_call(
        "f", {"flag": True, "none": None, "text": "it's \"x\"", "n": 2.5}
    )
    assert call == "f(flag=True, none=None, text='it\\'s \"x\"', n=2.5)"
    # The string must be valid Python, because BFCL runs it with eval.
    compile(call, "<call>", "eval")


# --- decode_turns -------------------------------------------------------------


def test_decode_turns_groups_requests_by_user_turn():
    records = [
        {"turn_index": 0, "tool_calls": [{"name": "get_watchlist", "arguments": {}}]},
        {"turn_index": 0, "tool_calls": []},  # final text reply: dropped
        {
            "turn_index": 2,
            "tool_calls": [{"name": "get_stock_info", "arguments": {"symbol": "AAPL"}}],
        },
        {
            "turn_index": 2,
            "tool_calls": [
                {"name": "place_order", "arguments": {"order_type": "Buy", "amount": 100}}
            ],
        },
    ]
    assert decode_turns(records, 3) == [
        [["get_watchlist()"]],
        [],
        [["get_stock_info(symbol='AAPL')"], ["place_order(order_type='Buy', amount=100)"]],
    ]


# --- match_calls --------------------------------------------------------------


def test_match_calls_ignores_order_and_int_float():
    gt = ["get_stock_info(symbol='AAPL')", "place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=100)"]
    model = ["place_order(order_type='Buy', symbol='AAPL', price=227.16, amount=100.0)", "get_stock_info(symbol='AAPL')"]
    result = match_calls(model, gt)
    assert result["names_exact"] and result["args_exact"]
    assert result["missing_calls"] == [] and result["extra_calls"] == []


def test_match_calls_reports_missing_and_extra():
    gt = ["get_stock_info(symbol='AAPL')", "place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=100)"]
    model = ["place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=10)"]
    result = match_calls(model, gt)
    assert not result["names_exact"] and not result["args_exact"]
    assert len(result["missing_calls"]) == 2
    assert len(result["extra_calls"]) == 1


# --- score_session (BFCL state and response checks) ---------------------------


@pytest.mark.parametrize("long_context", [False, True])
def test_ground_truth_scores_perfect(long_context):
    task = load_task(TASK_118)
    scores = score_session(task, ground_truth_as_decoded(task), long_context=long_context)
    assert scores["scored"]
    assert scores["session_success"] is True
    assert scores["turns_ok"] == scores["turns_total"] == 5
    assert scores["first_failed_turn"] is None
    assert scores["call_match_rates"]["args_exact"] == 1.0


@pytest.mark.parametrize("long_context", [False, True])
def test_every_test_task_ground_truth_passes(long_context):
    with open(ROOT / "data/tasks/test.jsonl", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    scored = 0
    for task in tasks:
        if not task.get("ground_truth"):
            continue
        scores = score_session(
            task, ground_truth_as_decoded(task), long_context=long_context
        )
        assert scores["session_success"], (task["id"], scores["turns"])
        scored += 1
    assert scored == 12  # 10 BFCL tasks + 2 early-detail tasks


def test_skipping_price_check_fails_that_turn():
    """The pattern seen on the Pi: place_order without get_stock_info first."""
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    decoded[2] = [["place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=100)"]]
    scores = score_session(task, decoded, long_context=False)
    assert scores["session_success"] is False
    assert scores["first_failed_turn"] == 2
    turn = scores["turns"][2]
    assert turn["state_ok"] is True  # the order itself is right
    assert turn["response_ok"] is False  # but the price lookup is missing
    assert turn["error_type"] == "execution_response_mismatch"
    assert scores["turns_ok"] == 4  # the other turns still pass


def test_wrong_argument_fails_state_check():
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    decoded[2] = [[
        "get_stock_info(symbol='AAPL')",
        "place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=10)",
    ]]
    scores = score_session(task, decoded, long_context=False)
    turn = scores["turns"][2]
    assert turn["ok"] is False and turn["state_ok"] is False
    assert turn["error_type"] == "instance_state_mismatch"
    assert "orders" in turn["state_differences"]


def test_order_within_turn_does_not_matter_and_extra_reads_are_allowed():
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    # Two separate requests in turn 2, plus an extra read-only call in turn 0.
    decoded[0] = [["get_watchlist()", "get_account_info()"]]
    decoded[2] = [
        ["get_stock_info(symbol='AAPL')"],
        ["place_order(order_type='Buy',symbol='AAPL',price=227.16,amount=100)"],
    ]
    scores = score_session(task, decoded, long_context=False)
    assert scores["session_success"] is True
    assert scores["turns"][0]["call_match"]["names_exact"] is False
    assert scores["turns"][0]["call_match"]["names_cover"] is True


def test_turn_without_calls_is_an_empty_response():
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    decoded[3] = []
    scores = score_session(task, decoded, long_context=False)
    assert scores["turns"][3]["error_type"] == "empty_turn_model_response"
    assert scores["first_failed_turn"] == 3


def test_scoring_runs_are_isolated():
    """Instances are cached by name inside BFCL; two scorings must not mix."""
    task = load_task(TASK_118)
    bad = ground_truth_as_decoded(task)
    bad[1] = [["remove_stock_from_watchlist(symbol='AAPL')"]]
    assert score_session(task, bad, long_context=False)["session_success"] is False
    good = score_session(task, ground_truth_as_decoded(task), long_context=False)
    assert good["session_success"] is True


def test_task_without_ground_truth_is_not_scored():
    task = copy.deepcopy(load_task(TASK_118))
    task["ground_truth"] = []
    assert score_session(task, [], long_context=False)["scored"] is False


# --- review fixes -------------------------------------------------------------


def test_invalid_tool_name_does_not_stop_scoring():
    """BFCL records a hallucinated name as an execution error and moves on."""
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    decoded[0] = [["get-watchlist()", "get watchlist()"], ["get_watchlist()"]]
    scores = score_session(task, decoded, long_context=False)
    assert scores["scored"] is True
    assert scores["session_success"] is True
    assert len(scores["turns"][0]["call_match"]["extra_calls"]) == 2


def test_keyword_argument_name_is_safe():
    call = format_python_call("get_stock_info", {"from": "AAPL", "a-b": 1, "symbol": "X"})
    assert call == "get_stock_info(symbol='X', **{'from': 'AAPL', 'a-b': 1})"
    compile(call, "<call>", "eval")
    task = load_task(TASK_118)
    decoded = ground_truth_as_decoded(task)
    decoded[0] = [["get_watchlist()", call]]
    # Runs as an execution error inside BFCL, not as a crash.
    assert score_session(task, decoded, long_context=False)["session_success"] is True


def test_empty_ground_truth_turn_is_skipped_like_bfcl():
    task = copy.deepcopy(load_task(TASK_118))
    task["ground_truth"][1] = []  # pretend turn 1 should have no call
    decoded = ground_truth_as_decoded(task)
    decoded[1] = [["get_watchlist()"]]  # read-only call anyway
    scores = score_session(task, decoded, long_context=False)
    assert scores["session_success"] is True
    assert scores["turns_total"] == 4
    assert scores["turns"][1]["skipped"] is True
    assert scores["irrelevance_violations"] == 1


def test_true_does_not_match_one():
    gt = ["f(x=1)"]
    assert match_calls(["f(x=True)"], gt)["args_exact"] is False
    assert match_calls(["f(x=1.0)"], gt)["args_exact"] is True


def test_message_state_mismatch_is_json_serializable():
    # MessageAPI.generated_ids is a set. A wrong send_message put it in
    # state_differences and write_session_log crashed the whole split.
    task = load_task("multi_turn_long_context_145")
    decoded = ground_truth_as_decoded(task)
    decoded[3] = [["send_message(receiver_id='USR999',message='hi')"]]
    scores = score_session(task, decoded, long_context=True)
    assert scores["turns"][3]["error_type"] == "instance_state_mismatch"
    json.dumps(scores)
