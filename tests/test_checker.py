"""The checker stops made-up values and lets supported ones through."""

import json

from a1_agent.checker import CallChecker
from a1_agent.harness import AgentHarness


def call(name, /, **arguments):
    return {"name": name, "arguments": arguments}


def order(price, amount=100):
    return call("place_order", order_type="Buy", symbol="XYZ", price=price, amount=amount)


def test_guessed_price_is_blocked_until_looked_up():
    checker = CallChecker()
    checker.new_turn("Buy 100 shares of XYZ at the current market price")
    assert "get_stock_info" in checker.problem(order(100))  # 100 is the share count, not a price
    checker.record(call("get_stock_info", symbol="XYZ"), json.dumps({"price": 150.0}))
    assert "150.0" in checker.problem(order(99))
    assert checker.problem(order(150)) is None


def test_price_from_an_earlier_turn_or_the_user_is_allowed():
    checker = CallChecker()
    checker.record(call("get_stock_info", symbol="XYZ"), json.dumps({"price": 150.0}))
    checker.new_turn("Buy XYZ at the price you saw earlier")
    assert checker.problem(order(150.0)) is None
    checker = CallChecker()
    checker.new_turn("Buy 10 shares of XYZ at $1,120.50")
    assert checker.problem(order(1120.5, 10)) is None


def test_company_name_and_unseen_symbol_are_blocked_once():
    checker = CallChecker()
    checker.new_turn("Add Quasar Ltd. to my watchlist")
    assert "get_symbol_by_name" in checker.problem(call("add_to_watchlist", stock="Quasar Ltd."))
    assert checker.problem(call("add_to_watchlist", stock="QUAS"))
    assert checker.problem(call("add_to_watchlist", stock="QUAS")) is None  # the model insisted
    checker.record(call("get_symbol_by_name", name="Quasar Ltd."), json.dumps({"symbol": "QUAS"}))
    assert checker.problem(call("get_stock_info", symbol="QUAS")) is None


def test_ids_and_repeated_orders():
    checker = CallChecker()
    checker.new_turn("Message John about order 12446")
    assert "get_user_id" in checker.problem(call("send_message", receiver_id="John", message="hi"))
    assert checker.problem(call("get_order_details", order_id=12446)) is None
    assert "get_order_history" in checker.problem(call("get_order_details", order_id=1))
    checker.record(order(150.0), json.dumps({"order_id": 5}))
    assert "already placed" in checker.problem(order(150))
    checker.new_turn("Buy the same again")
    assert "already placed" not in (checker.problem(order(150)) or "")


def test_user_price_wins_over_the_market_price():
    checker = CallChecker()
    checker.new_turn("Buy 100 shares of XYZ at 25.50 USD per share")
    checker.record(call("get_stock_info", symbol="XYZ"), json.dumps({"price": 88.34}))
    assert "25.5" in checker.problem(order(88.34))
    assert checker.problem(order(25.5)) is None
    checker.new_turn("I have $5000. Buy XYZ at the market price")
    assert checker.problem(order(88.34, 50)) is None


def test_names_and_quoted_text_follow_the_user():
    checker = CallChecker()
    checker.new_turn("Send 'NVDA and QUAS.' to Jane, user ID USR007")
    assert "Jane" in checker.problem(call("get_user_id", user="JANE"))
    assert checker.problem(call("get_user_id", user="Jane")) is None
    assert "exactly" in checker.problem(call("send_message", receiver_id="USR007", message="NVDA and QUAS"))
    assert checker.problem(call("send_message", receiver_id="USR007", message="NVDA and QUAS.")) is None


class ScriptedClient:
    cache_prompt, seed = True, 1

    def __init__(self, *replies):
        self.replies, self.choices = list(replies), []

    def chat(self, messages, *, tools=None, tool_choice=None):
        self.choices.append(tool_choice)
        reply = self.replies.pop(0)
        message = {"role": "assistant", "content": reply if isinstance(reply, str) else ""}
        if isinstance(reply, dict):
            message["tool_calls"] = [{"id": "c", "type": "function", "function": {
                "name": reply["name"], "arguments": json.dumps(reply["arguments"])}}]
        return {"message": message, "usage": {}, "timings": {}, "wall_s": 0.0}


def run(*replies, **parts):
    client = ScriptedClient(*replies)
    harness = AgentHarness(client, ["TradingBot"], **parts)
    task = {"id": "t", "question": [[{"role": "user", "content": "Add Quasar Ltd. to my watchlist"}]],
            "initial_config": {}, "involved_classes": ["TradingBot"]}
    return harness.run_task(task), client


def test_blocked_call_never_runs_and_is_brought_back_up():
    result, client = run(
        call("add_to_watchlist", stock="Quasar Ltd."), "I could not do it.",
        call("get_symbol_by_name", name="Quasar Ltd."), call("add_to_watchlist", stock="QUAS"), "Done.",
        checker=True, nudge=True)
    assert result.error is None
    assert [c["name"] for t in result.turns for c in t.tool_calls] == ["get_symbol_by_name", "add_to_watchlist"]
    assert [c["name"] for t in result.turns for c in t.blocked_calls] == ["add_to_watchlist"]
    assert client.choices == ["auto", "auto", "required", "auto", "auto"]


def test_everything_is_off_by_default():
    result, client = run(call("add_to_watchlist", stock="Quasar Ltd."), "Done.")
    assert result.error is None and client.choices == ["auto", "auto"]
    assert not any(t.blocked_calls or t.nudged for t in result.turns)
