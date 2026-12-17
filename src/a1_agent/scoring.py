"""Score agent sessions against BFCL multi-turn ground truth.

Two kinds of score are produced for every session:

* State-based (BFCL's own definition). The model's calls and the ground-truth
  calls are executed on fresh backend instances, turn by turn. After each turn
  BFCL's ``state_checker`` compares the instances and ``response_checker``
  checks that every ground-truth result appears among the model's results so
  far. ``session_success`` is True only if every turn passes, which is what
  BFCL's ``multi_turn_checker`` reports. Unlike that function we keep going
  after the first failure, so per-turn numbers are available for every turn.
  Turns after a failure are judged on the model's own (possibly diverged)
  state, so they can fail because of an earlier mistake. A turn whose ground
  truth is empty is skipped, as BFCL's checker does; if the model called a
  tool there anyway it is flagged as ``irrelevance_violation`` but does not
  change ``session_success``.

* Call match (state independent). Each turn's calls are compared with the
  ground-truth calls for that turn by tool name and by name plus arguments.
  This tells you which step went wrong even when the state check cannot.

Scoring needs the tool calls with their arguments, so it only works on session
logs written after the harness started recording ``tool_calls`` per request.
"""

from __future__ import annotations

import ast
import copy
import uuid
from collections import Counter
from typing import Any

from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
    response_checker,
    state_checker,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
    execute_multi_turn_func_call,
    is_empty_execute_response,
)

from a1_agent.backends import drop_cached_instances, format_tool_call


def decode_turns(
    turn_records: list[dict[str, Any]], n_user_turns: int
) -> list[list[list[str]]]:
    """Group logged requests into BFCL's decoded form.

    ``turn_records`` are the per-request entries the harness logs (one per
    model call), each with ``turn_index`` (the user turn) and ``tool_calls``
    (a list of ``{"name", "arguments"}``). The result has one entry per user
    turn; each entry is a list of steps, and each step is a list of call
    strings in BFCL's ``name(arg=value)`` form. Requests with no calls are
    dropped, so a turn where the model never called a tool is ``[]``.
    """
    decoded: list[list[list[str]]] = [[] for _ in range(n_user_turns)]
    for record in turn_records:
        index = int(record["turn_index"])
        if not 0 <= index < n_user_turns:
            continue
        calls = record.get("tool_calls") or []
        step = [
            format_tool_call(c)
            for c in calls
            if c.get("name")
        ]
        if step:
            decoded[index].append(step)
    return decoded


def parse_call_string(call: str) -> tuple[str, dict[str, Any]]:
    """Parse ``name(a=1, b='x')`` into ``("name", {"a": 1, "b": "x"})``."""
    node = ast.parse(call.strip(), mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError(f"not a call: {call!r}")
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    args: dict[str, Any] = {}
    for position, value in enumerate(node.args):
        args[f"_pos{position}"] = _literal(value)
    for keyword in node.keywords:
        if keyword.arg is not None:
            args[keyword.arg] = _literal(keyword.value)
    return name, args


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except ValueError:
        return ast.unparse(node)


def _canonical(value: Any) -> Any:
    """Make a value hashable and compare ints and equal floats alike."""
    if isinstance(value, bool):
        return ("bool", value)  # keep True apart from 1
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _canonical(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v) for v in value)
    return value


def _parse_or_raw(call: str) -> tuple[str, dict[str, Any]]:
    """Parse a call, or keep the raw text when it is not valid Python.

    A model can name a tool that is not a Python identifier (get-watchlist),
    which BFCL just records as an execution error. It must not stop scoring.
    """
    try:
        return parse_call_string(call)
    except (SyntaxError, ValueError):
        return call, {}


def _call_key(name: str, args: dict[str, Any]) -> tuple[str, Any]:
    return name, _canonical(args)


def match_calls(
    model_calls: list[str], ground_truth_calls: list[str]
) -> dict[str, Any]:
    """Compare one turn's calls with the ground truth, ignoring order."""
    model_parsed = [_parse_or_raw(c) for c in model_calls]
    gt_parsed = [_parse_or_raw(c) for c in ground_truth_calls]

    model_names = Counter(name for name, _ in model_parsed)
    gt_names = Counter(name for name, _ in gt_parsed)
    model_full = Counter(_call_key(n, a) for n, a in model_parsed)
    gt_full = Counter(_call_key(n, a) for n, a in gt_parsed)

    missing = list((gt_full - model_full).elements())
    extra = list((model_full - gt_full).elements())
    return {
        "names_exact": model_names == gt_names,
        "names_cover": not (gt_names - model_names),
        "args_exact": model_full == gt_full,
        "args_cover": not missing,
        "missing_calls": [f"{n}{dict(a)}" for n, a in missing],
        "extra_calls": [f"{n}{dict(a)}" for n, a in extra],
    }


def _plain(value: Any) -> Any:
    """Turn BFCL sets (e.g. MessageAPI.generated_ids) into lists so logs stay JSON."""
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(item) for item in value), key=repr)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _short(value: Any, limit: int = 300) -> Any:
    value = _plain(value)
    text = repr(value)
    return value if len(text) <= limit else text[:limit] + "..."


def score_session(
    task: dict[str, Any],
    decoded: list[list[list[str]]],
    *,
    long_context: bool,
) -> dict[str, Any]:
    """Score one session. ``decoded`` comes from :func:`decode_turns`.

    ``long_context`` must match the mode the session ran in, because it
    changes the backend data (for example the watch list) the model saw.
    """
    ground_truth: list[list[str]] = task.get("ground_truth") or []
    if not ground_truth:
        return {"scored": False, "reason": "task has no ground_truth"}
    if len(decoded) < len(ground_truth):
        decoded = decoded + [[] for _ in range(len(ground_truth) - len(decoded))]

    prefix = f"a1score_{uuid.uuid4().hex}"
    model_name = f"{prefix}_model"
    gt_name = f"{prefix}_gt"
    initial_config = task.get("initial_config") or {}
    involved = task["involved_classes"]
    test_id = task["id"]

    turns: list[dict[str, Any]] = []
    all_model_results: list[str] = []
    try:
        for index, gt_calls in enumerate(ground_truth):
            steps = decoded[index]
            model_instances: dict[str, Any] = {}
            for step in steps:
                results, model_instances = execute_multi_turn_func_call(
                    step,
                    initial_config,
                    involved,
                    model_name=model_name,
                    test_entry_id=test_id,
                    long_context=long_context,
                )
                all_model_results.extend(results)
            if not model_instances:
                # No calls this turn: still load the instances so the state
                # check compares the model's current state.
                _, model_instances = execute_multi_turn_func_call(
                    [],
                    initial_config,
                    involved,
                    model_name=model_name,
                    test_entry_id=test_id,
                    long_context=long_context,
                )
            gt_results, gt_instances = execute_multi_turn_func_call(
                gt_calls,
                initial_config,
                involved,
                model_name=gt_name,
                test_entry_id=test_id,
                long_context=long_context,
            )

            model_calls = [call for step in steps for call in step]
            record: dict[str, Any] = {
                "turn": index,
                "ground_truth_calls": list(gt_calls),
                "model_calls": model_calls,
                "call_match": match_calls(model_calls, gt_calls),
            }

            if not gt_calls:
                # BFCL's multi_turn_checker skips these turns. Note a call
                # here as a diagnostic, without counting the turn either way.
                record.update(
                    ok=None,
                    skipped=True,
                    irrelevance_violation=bool(model_calls),
                    state_ok=None,
                    response_ok=None,
                    error_type=None,
                )
                turns.append(record)
                continue

            if not steps or is_empty_execute_response(steps):
                record.update(
                    ok=False,
                    state_ok=False,
                    response_ok=False,
                    error_type="empty_turn_model_response",
                )
                turns.append(record)
                continue

            state = state_checker(model_instances, gt_instances)
            response = response_checker(all_model_results, gt_results, index)
            ok = state["valid"] and response["valid"]
            error_type = None
            if not state["valid"]:
                error_type = "instance_state_mismatch"
                record["state_differences"] = {
                    attr: {k: _short(v) for k, v in diff.items()}
                    for attr, diff in state["details"]["differences"].items()
                }
            elif not response["valid"]:
                error_type = "execution_response_mismatch"
                record["missing_results"] = [
                    _short(item) for item in response["details"]["missing_items"]
                ]
            record.update(
                ok=ok,
                state_ok=state["valid"],
                response_ok=response["valid"],
                error_type=error_type,
            )
            turns.append(record)
    finally:
        drop_cached_instances(model_name)
        drop_cached_instances(gt_name)

    judged = [t for t in turns if t["ok"] is not None]
    n_turns = len(judged)
    n_ok = sum(1 for t in judged if t["ok"])
    first_fail = next((t["turn"] for t in judged if not t["ok"]), None)

    def rate(key: str) -> float | None:
        if not judged:
            return None
        return sum(1 for t in judged if t["call_match"][key]) / n_turns

    return {
        "scored": True,
        "long_context": long_context,
        "session_success": n_ok == n_turns,
        "first_failed_turn": first_fail,
        "turns_ok": n_ok,
        "turns_total": n_turns,
        "per_turn_accuracy": n_ok / n_turns if n_turns else None,
        "irrelevance_violations": sum(
            1 for t in turns if t.get("irrelevance_violation")
        ),
        "call_match_rates": {
            "names_exact": rate("names_exact"),
            "names_cover": rate("names_cover"),
            "args_exact": rate("args_exact"),
            "args_cover": rate("args_cover"),
        },
        "turns": turns,
    }


def score_isolated_turns(task: dict, decoded: list, *, long_context: bool) -> dict:
    """Score each prediction after a correct prefix, excluding reference turns."""
    rows = []
    reference = task["ground_truth"]
    for index in range(len(reference)):
        prefix = [[calls] if calls else [] for calls in reference[:index]]
        partial = dict(task, ground_truth=reference[:index + 1])
        scored = score_session(partial, prefix + [decoded[index]], long_context=long_context)
        rows.append(scored["turns"][-1])
    judged = [row for row in rows if row["ok"] is not None]
    correct = sum(row["ok"] for row in judged)
    return {
        "scored": True, "teacher_forced": True, "session_success": None,
        "turns": rows, "turns_ok": correct, "turns_total": len(judged),
        "per_turn_accuracy": correct / len(judged) if judged else None,
        "first_failed_turn": next((r["turn"] for r in judged if not r["ok"]), None),
        "call_match_rates": {
            key: sum(r["call_match"][key] for r in judged) / len(judged)
            for key in ("names_exact", "names_cover", "args_exact", "args_cover") if judged
        },
    }


def _same_value(actual: Any, expected: Any) -> bool:
    """Compare an argument with an expected value.

    Numbers match within 1e-6 and words match ignoring case (BFCL accepts
    'buy' as well as 'Buy'). A number given as a string does not match: the
    backend rejects it, so it cannot have done the job.
    """
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)):
            return False
        return abs(float(actual) - float(expected)) < 1e-6
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.lower() == expected.lower()
    return actual == expected


def _call_matches(call: dict[str, Any], wanted: dict[str, Any]) -> bool:
    arguments = call.get("arguments") or {}
    return call.get("name") == wanted["name"] and all(
        _same_value(arguments.get(key), value)
        for key, value in wanted.get("args", {}).items()
    )


def _calls_in_turn(turn_records: list[dict[str, Any]], turn: int) -> list[dict[str, Any]]:
    return [
        call
        for record in turn_records
        if int(record.get("turn_index", -1)) == turn
        for call in record.get("tool_calls") or []
    ]


def initial_orders(task: dict[str, Any]) -> dict[Any, Any]:
    """The task's starting orders, keyed the way TradingBot keys them."""
    orders = ((task.get("initial_config") or {}).get("TradingBot") or {}).get(
        "orders", {}
    )
    return {
        int(k) if isinstance(k, str) and k.isdigit() else k: copy.deepcopy(v)
        for k, v in orders.items()
    }


def check_early_detail_used(
    check: dict[str, Any],
    turn_records: list[dict[str, Any]],
    trading_bot: Any | None,
    orders_before_final_turn: dict[Any, Any],
) -> dict[str, Any]:
    """Did the model reuse a value it only saw early in the session?

    ``check`` is an ``early_detail_used`` success_check. It passes only if:

    * the value was planted: in ``needle_turn`` the model made ``needle_call``;
    * the value was used: in ``final_turn`` it made ``required_call`` with the
      expected arguments;
    * it was not looked up again: none of ``forbidden_calls`` in any turn
      after ``needle_turn``;
    * the action took effect in the final turn: exactly one order was created
      or changed during that turn (compared with ``orders_before_final_turn``)
      and it matches ``order_matches``.
    """
    needle_turn = int(check.get("needle_turn", 0))
    final_turn = int(check["final_turn"])

    planted = True
    if check.get("needle_call"):
        planted = any(
            _call_matches(call, check["needle_call"])
            for call in _calls_in_turn(turn_records, needle_turn)
        )

    final_calls = _calls_in_turn(turn_records, final_turn)
    used_value = any(_call_matches(call, check["required_call"]) for call in final_calls)

    forbidden = set(check.get("forbidden_calls", []))
    looked_up_again = [
        {"turn": turn, "name": call.get("name")}
        for turn in range(needle_turn + 1, final_turn + 1)
        for call in _calls_in_turn(turn_records, turn)
        if call.get("name") in forbidden
    ]

    orders_after = getattr(trading_bot, "orders", {}) or {}
    changed = [
        order
        for key, order in orders_after.items()
        if orders_before_final_turn.get(key) != order
    ]
    wanted = check.get("order_matches")
    state_ok = len(changed) == 1 and (
        not wanted
        or (
            isinstance(changed[0], dict)
            and all(_same_value(changed[0].get(k), v) for k, v in wanted.items())
        )
    )

    passed = planted and used_value and not looked_up_again and state_ok
    return {
        "passed": passed,
        "planted": planted,
        "used_early_value": used_value,
        "looked_up_again": looked_up_again,
        "state_ok": state_ok,
        "orders_changed_in_final_turn": len(changed),
        "final_turn_calls": [call.get("name") for call in final_calls],
    }
