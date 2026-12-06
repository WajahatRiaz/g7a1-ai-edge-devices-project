"""Tests for the two early-detail tasks and their success check.

The point of these tasks is that the model must carry a value from the first
turn to the last one. So the tests check that the value appears only in the
first turn's tool output (not in any user message, the system prompt, or a
later tool result), and that the check fails when the model looks the value
up again or uses a wrong one.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from a1_agent.harness import AgentHarness
from test_harness_logging import ScriptedClient, load_task, replies_for

ROOT = Path(__file__).resolve().parents[1]

PRICE_TASK = "long_extra_01_early_price"
ORDER_TASK = "long_extra_02_early_order_id"
EARLY_TASKS = [PRICE_TASK, ORDER_TASK]


def run_session(task: dict, replies: list[list[str]], long_context: bool = False):
    harness = AgentHarness(
        ScriptedClient(replies), ["TradingBot", "MessageAPI"], long_context=long_context
    )
    return harness, harness.run_task(task)


def needle_text(task: dict) -> str:
    needle = task["success_check"]["needle"]
    return repr(needle) if isinstance(needle, float) else str(needle)


def messages_by_user_turn(messages: list[dict]) -> list[list[dict]]:
    """Split the chat into user turns (system prompt dropped)."""
    turns: list[list[dict]] = []
    for message in messages[1:]:
        if message["role"] == "user":
            turns.append([])
        turns[-1].append(message)
    return turns


def test_both_early_detail_tasks_are_in_the_test_split():
    with open(ROOT / "data/tasks/test.jsonl", encoding="utf-8") as f:
        test_ids = {json.loads(line)["id"] for line in f}
    assert set(EARLY_TASKS) <= test_ids
    for task_id in EARLY_TASKS:
        task = load_task(task_id)
        assert task["needs_early_detail"] is True
        assert task["success_check"]["type"] == "early_detail_used"
        assert len(task["ground_truth"]) == len(task["question"])


@pytest.mark.parametrize("long_context", [False, True])
@pytest.mark.parametrize("task_id", EARLY_TASKS)
def test_needle_appears_only_in_the_first_turn_tool_output(task_id, long_context):
    task = load_task(task_id)
    needle = needle_text(task)
    harness, result = run_session(task, replies_for(task["ground_truth"]), long_context)

    # Never typed by the user, never in the system prompt.
    for turn in task["question"]:
        for message in turn:
            assert needle not in message["content"]
    assert needle not in harness.system_prompt

    turns = messages_by_user_turn(result.messages)
    assert len(turns) == len(task["question"])
    first_tool_output = " ".join(
        m["content"] for m in turns[0] if m["role"] == "tool"
    )
    assert needle in first_tool_output
    for later in turns[1:-1]:
        for message in later:
            if message["role"] == "tool":
                assert needle not in message["content"], (
                    f"{needle} leaks into a later tool result"
                )


@pytest.mark.parametrize("long_context", [False, True])
@pytest.mark.parametrize("task_id", EARLY_TASKS)
def test_ground_truth_passes_check_and_bfcl_scoring(task_id, long_context):
    task = load_task(task_id)
    _, result = run_session(task, replies_for(task["ground_truth"]), long_context)
    assert result.error is None
    assert result.success is True
    assert result.success_check_detail["passed"] is True
    assert result.scores["session_success"] is True
    assert result.scores["turns_ok"] == len(task["question"])


def replace_last_turn(task: dict, calls: list[str]) -> list[list[str]]:
    gt = [list(c) for c in task["ground_truth"]]
    gt[-1] = calls
    return replies_for(gt)


def test_looking_the_price_up_again_fails():
    task = load_task(PRICE_TASK)
    replies = replace_last_turn(
        task,
        [
            "get_stock_info(symbol='NVDA')",
            "place_order(order_type='Buy',symbol='NVDA',price=220.34,amount=10)",
        ],
    )
    _, result = run_session(task, replies)
    detail = result.success_check_detail
    assert result.success is False
    assert detail["used_early_value"] is True
    assert detail["looked_up_again"] == [{"turn": 3, "name": "get_stock_info"}]


def test_wrong_price_fails():
    task = load_task(PRICE_TASK)
    replies = replace_last_turn(
        task, ["place_order(order_type='Buy',symbol='NVDA',price=227.16,amount=10)"]
    )
    _, result = run_session(task, replies)
    assert result.success is False
    assert result.success_check_detail["used_early_value"] is False
    assert result.success_check_detail["state_ok"] is False


def test_cancelling_the_wrong_order_fails():
    """12345 is the old order (and the account id): a tempting wrong guess."""
    task = load_task(ORDER_TASK)
    _, result = run_session(task, replace_last_turn(task, ["cancel_order(order_id=12345)"]))
    assert result.success is False
    assert result.success_check_detail["used_early_value"] is False
    assert result.success_check_detail["state_ok"] is False


def test_checking_order_history_first_fails():
    task = load_task(ORDER_TASK)
    replies = replace_last_turn(
        task, ["get_order_history()", "cancel_order(order_id=12446)"]
    )
    _, result = run_session(task, replies)
    assert result.success is False
    assert result.success_check_detail["looked_up_again"] == [
        {"turn": 3, "name": "get_order_history"}
    ]
    assert result.success_check_detail["state_ok"] is True


def test_no_call_in_the_last_turn_fails():
    task = load_task(ORDER_TASK)
    _, result = run_session(task, replace_last_turn(task, []))
    assert result.success is False
    assert result.success_check_detail["final_turn_calls"] == []


def test_task_files_match_the_generator(tmp_path):
    """data/tasks/*.jsonl must be what scripts/prepare_tasks.py writes."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/prepare_tasks.py"), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for name in ("train.jsonl", "test.jsonl", "long_extra.jsonl", "all_bfcl_subset.jsonl", "split_summary.json"):
        assert (tmp_path / name).read_text() == (ROOT / "data/tasks" / name).read_text(), name


# --- cases from the independent review ---------------------------------------


def with_turn(task: dict, turn: int, calls: list[str]) -> list[list[str]]:
    gt = [list(c) for c in task["ground_truth"]]
    gt[turn] = calls
    return replies_for(gt)


def test_sell_order_at_the_right_price_fails():
    task = load_task(PRICE_TASK)
    replies = with_turn(
        task, 3, ["place_order(order_type='Sell',symbol='NVDA',price=220.34,amount=10)"]
    )
    _, result = run_session(task, replies)
    assert result.success is False
    assert result.success_check_detail["used_early_value"] is False


def test_lowercase_buy_is_accepted():
    task = load_task(PRICE_TASK)
    replies = with_turn(
        task, 3, ["place_order(order_type='buy',symbol='NVDA',price=220.34,amount=10)"]
    )
    _, result = run_session(task, replies)
    assert result.success is True


def test_looking_up_in_a_middle_turn_fails():
    task = load_task(PRICE_TASK)
    replies = with_turn(
        task, 2, ["get_watchlist()", "get_order_history()", "get_stock_info(symbol='NVDA')"]
    )
    _, result = run_session(task, replies)
    assert result.success is False
    assert result.success_check_detail["looked_up_again"] == [
        {"turn": 2, "name": "get_stock_info"}
    ]


def test_any_stock_lookup_after_turn_one_fails_for_the_price_task():
    # In long-context mode every symbol's filler contains 220.34.
    task = load_task(PRICE_TASK)
    replies = with_turn(
        task, 1,
        ["get_transaction_history()", "get_available_stocks(sector='Technology')",
         "get_stock_info(symbol='GOOG')"],
    )
    _, result = run_session(task, replies, long_context=True)
    assert result.success is False


def test_skipping_the_planting_call_fails():
    task = load_task(PRICE_TASK)
    _, result = run_session(task, with_turn(task, 0, []))
    assert result.success is False
    assert result.success_check_detail["planted"] is False


def test_order_placed_too_early_does_not_count():
    """Buying in turn 1 and failing in the last turn must not pass."""
    task = load_task(PRICE_TASK)
    gt = [list(c) for c in task["ground_truth"]]
    gt[0] = gt[0] + ["place_order(order_type='Buy',symbol='NVDA',price=220.34,amount=10)"]
    gt[3] = []
    _, result = run_session(task, replies_for(gt))
    assert result.success is False
    assert result.success_check_detail["orders_changed_in_final_turn"] == 0


def test_wrong_order_then_right_order_fails():
    task = load_task(PRICE_TASK)
    replies = with_turn(
        task, 3,
        ["place_order(order_type='Buy',symbol='NVDA',price=227.16,amount=10)",
         "place_order(order_type='Buy',symbol='NVDA',price=220.34,amount=10)"],
    )
    _, result = run_session(task, replies)
    assert result.success is False
    assert result.success_check_detail["orders_changed_in_final_turn"] == 2


def test_number_sent_as_text_fails():
    task = load_task(ORDER_TASK)
    _, result = run_session(task, with_turn(task, 3, ["cancel_order(order_id='12446')"]))
    assert result.success is False


def test_final_turn_calls_split_over_several_requests_pass():
    task = load_task(ORDER_TASK)
    replies = replies_for(task["ground_truth"][:3])
    # Last turn: a harmless read, then the cancel in a second request.
    replies += [["get_watchlist()"], ["cancel_order(order_id=12446)"], []]
    _, result = run_session(task, replies)
    assert result.success is True
    assert result.success_check_detail["final_turn_calls"] == ["get_watchlist", "cancel_order"]
