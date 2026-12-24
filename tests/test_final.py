"""Regression checks for the A1 experiment controls. No model server required."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from a1_agent.client import LlamaServerClient
from a1_agent.context import OutputPolicy
from a1_agent.harness import AgentHarness, write_session_log
from a1_agent.parse import validate_call
from test_harness_logging import ScriptedClient, load_task, replies_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from final_runs import course_recipes, resolve_stack
from managed_server import buffer_sizes
from summarize_final import accuracy, full_split_metrics


def test_course_chain_preserves_workload_and_selected_weights():
    recipes = course_recipes(yaml.safe_load((ROOT / "configs/final.yaml").read_text(encoding="utf-8")))
    baseline = resolve_stack("a1_baseline", recipes)
    assert baseline["client"]["long_context"]
    assert not baseline["client"]["cache_prompt"]
    assert not baseline["client"]["pass_tools_api"]
    assert baseline["context_size"] == 16384
    for name in ("a1_q8", "a1_q4", "a1_mixed_c"):
        candidate = resolve_stack(name + "_filter", recipes)
        assert candidate["gguf"] == resolve_stack(name, recipes)["gguf"]
        assert candidate["context_size"] == 32768
        assert candidate["server"]["cache_type_k"] == "q8_0"
        assert candidate["client"]["cache_prompt"]
        assert candidate["client"]["long_context"]
        assert candidate["client"]["context_policy"] == "filter"


def test_device_summary_requires_complete_matched_split():
    first = dict(seed=1, time_s=10, energy_j=9, power_w=0.9, first_call_ms=30,
                 turn_ms=15, prefill_ms=2, decode_ms=10, tool_ms=1, peak_bytes=50,
                 max_c=40, throttled="", pi_success=True)
    tasks = {"a", "b"}
    assert full_split_metrics({"a": first}, tasks) == {}
    second = dict(first, time_s=20, energy_j=None, peak_bytes=60, pi_success=False)
    summary = full_split_metrics({"a": first, "b": second}, tasks)
    assert summary["time_s"] == 15 and summary["peak_bytes"] == 60
    assert summary["energy_j"] is None and summary["pi_success"] == 0.5
    with pytest.raises(ValueError, match="seed"):
        full_split_metrics({"a": first, "b": dict(second, seed=2)}, tasks)


def test_seed_zero_is_forwarded(monkeypatch):
    posted = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "done"}}]}

    def post(url, json, timeout, stream=False):
        posted.append(json)
        return Reply()

    monkeypatch.setattr("a1_agent.client.requests.post", post)
    LlamaServerClient(seed=0).chat([])
    LlamaServerClient().chat([])
    assert posted[0]["seed"] == 0
    assert "seed" not in posted[1]


def test_isolated_turns_restore_reference_state_and_do_not_count_as_sessions(tmp_path):
    task = load_task("multi_turn_long_context_118")
    calls = list(task["ground_truth"])
    calls[1] = ["get_watchlist()"]  # Fail to remove NVDA.
    harness = AgentHarness(ScriptedClient(replies_for(calls)), ["TradingBot"], long_context=False)
    result = harness.run_task(task, teacher_forced=True)
    assert result.error is None
    assert result.success is None
    assert result.scores["session_success"] is None
    assert [t["ok"] for t in result.scores["turns"]] == [True, False, True, True, True]
    write_session_log(result, tmp_path / "test" / "session.json")
    stats = accuracy(tmp_path, {task["id"]}, isolated=True)
    assert "session_success" not in stats
    assert stats["turns_ok"] == 4


@pytest.mark.parametrize("task_id", ["long_extra_01_early_price", "long_extra_02_early_order_id"])
def test_filter_retains_early_detail_and_shortens_history(task_id):
    task = load_task(task_id)
    client = ScriptedClient(replies_for(task["ground_truth"]))
    result = AgentHarness(client, ["TradingBot"], long_context=True,
                          policy=OutputPolicy("filter", 2000)).run_task(task)
    assert result.success is True
    assert any(step.tool_chars_raw > step.tool_chars_sent for step in result.turns)
    tool_messages = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert str(task["success_check"]["needle"]) in tool_messages[0]
    assert all(len(text) <= 2000 for text in tool_messages)


def test_old_and_full_output_policies():
    text = "x" * 12020
    assert OutputPolicy().render("other", text) == text[:12000] + "\n...[truncated 20 chars]"
    assert OutputPolicy("full").render("other", text) == text


def test_call_validity_checks_argument_types():
    schema = {"cancel_order": {"parameters": {
        "required": ["order_id"], "properties": {"order_id": {"type": "integer"}},
    }}}
    for value in ("12446", True):
        call = {"name": "cancel_order", "arguments": {"order_id": value}}
        assert not validate_call(call, set(schema), schema)["ok"]


def test_comparison_stacks_and_early_task_selection():
    recipes = yaml.safe_load((ROOT / "configs/final.yaml").read_text(encoding="utf-8"))
    control = resolve_stack("long_f16", recipes)
    quantized = resolve_stack("long_q8", recipes)
    assert control["gguf"] == quantized["gguf"]
    assert control["client"] == quantized["client"]
    assert control["server"]["cache_type_v"] == "f16"
    assert quantized["server"]["cache_type_v"] == "q8_0"
    assert quantized["context_size"] == 32768
    assert resolve_stack("filter", recipes)["client"]["context_policy"] == "filter"
    assert resolve_stack("baseline", recipes)["client"]["cache_prompt"] is False
    for name in ("early_fact_kv_q8", "long_extra_q8_cache"):
        cfg = yaml.safe_load((ROOT / f"configs/experiments/{name}.yaml").read_text(encoding="utf-8"))
        session = cfg["pi_scenarios"]["session"]
        assert session["split"] == "test" and cfg["client"]["long_context"]
        assert load_task(session["task_id"])["needs_early_detail"]


def test_buffer_log_and_cache_prefix_diagnostics(tmp_path):
    path = tmp_path / "server.log"
    path.write_text("CPU model buffer size = 1024.00 MiB\nCPU KV buffer size = 512.50 MiB\n")
    assert buffer_sizes(path) == {"model": 1024.0, "KV": 512.5}
    task = load_task("multi_turn_long_context_118")
    result = AgentHarness(ScriptedClient(replies_for(task["ground_truth"])),
                          ["TradingBot"], long_context=False).run_task(task)
    write_session_log(result, tmp_path / "log.json")
    log = json.loads((tmp_path / "log.json").read_text())
    assert log["cache_check"]["exact"] == len(result.turns) - 1
    assert log["cache_check"]["rendered_pairs"] == 0
    assert log["final_prompt_tokens"] == result.turns[-1].prompt_tokens


def test_server_error_text_reaches_the_session_error(monkeypatch):
    # llama-server explains a 400 (e.g. context overflow) in the body. The
    # runbook asks to disclose overflows, so the log must keep that text.
    import requests

    class Reply:
        status_code = 400
        text = '{"error":{"type":"exceed_context_size_error","message":"the request exceeds the available context size"}}'

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error: Bad Request for url: x", response=self)

    monkeypatch.setattr(
        "a1_agent.client.requests.post",
        lambda url, json, timeout, stream=False: Reply(),
    )
    with pytest.raises(requests.HTTPError, match="exceeds the available context size"):
        LlamaServerClient().chat([])


def test_failed_stack_does_not_cancel_the_rest_of_the_queue(monkeypatch, tmp_path):
    import final_runs

    ran = []

    def run_suite(args, name, cfg):
        ran.append(name)
        if name == "a1_q8":
            raise RuntimeError("context overflow")

    monkeypatch.setattr(final_runs, "run_suite", run_suite)
    monkeypatch.setattr(sys, "argv", ["final_runs.py", "config", "a1_q8", "a1_q8_filter",
                                      "--output", str(tmp_path)])
    with pytest.raises(SystemExit, match="a1_q8"):
        final_runs.main()
    assert ran == ["a1_q8", "a1_q8_filter"]


def test_filter_removes_long_watchlist_padding():
    # BFCL's watchlist filler ends with Ellipsis, which repr() prints as a bare
    # name. literal_eval rejected it, so the filter only truncated the padding.
    from a1_agent.backends import ToolRuntime

    task = load_task("multi_turn_long_context_118")
    runtime = ToolRuntime(task["initial_config"], task["involved_classes"],
                          test_entry_id=task["id"], long_context=True)
    try:
        raw, = runtime.execute([{"name": "get_watchlist", "arguments": {}}])
    finally:
        runtime.close()
    assert json.loads(OutputPolicy("filter", 4000).render("get_watchlist", raw)) == ["NVDA", "TSLA", "GOOG"]


def test_filter_removes_watchlist_padding_ending_in_ellipsis(monkeypatch):
    # setup.sh caps the filler, which drops the final Ellipsis; cover the uncapped form too.
    from a1_agent import context

    filler = ["YBTT", "ZRFRE", ...]
    monkeypatch.setattr(context.long_context, "WATCH_LIST_EXTENSION", filler)
    raw = repr(["NVDA", *filler])
    assert json.loads(OutputPolicy("filter", 4000).render("get_watchlist", raw)) == ["NVDA"]
