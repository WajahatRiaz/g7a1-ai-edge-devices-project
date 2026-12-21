"""Multi-turn agent loop with per-turn metric logging."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from a1_agent.backends import ToolRuntime
from a1_agent.checker import EMPTY_NUDGE, NUDGE, RULES, UNFINISHED, CallChecker
from a1_agent.client import LlamaServerClient
from a1_agent.context import OutputPolicy
from a1_agent.parse import parse_tool_calls, validate_call
from a1_agent.reference import replay_turn
from a1_agent.scoring import (
    check_early_detail_used,
    decode_turns,
    initial_orders,
    score_isolated_turns,
    score_session,
)
from a1_agent.schemas import (
    load_bfcl_tool_docs,
    schemas_system_prompt,
    tools_as_openai,
)


@dataclass
class TurnMetrics:
    turn_index: int
    user_chars: int
    prompt_tokens: int | None
    completion_tokens: int | None
    tokens_sent_est: int | None
    tokens_reprocessed: int | None
    prefill_ms: float | None
    decode_ms: float | None
    tool_ms: float | None
    wall_ms: float
    n_tool_calls: int
    call_validity: list[dict[str, Any]]
    cache_prompt: bool
    # Prompt tokens served from llama-server's prefix cache (timings.cache_n).
    tokens_cached: int | None = None
    previous_prompt_tokens: int | None = None
    template_prefix_preserved: bool | None = None
    tool_chars_raw: int = 0
    tool_chars_sent: int = 0
    elapsed_ms: float | None = None
    # The parsed calls with their arguments, needed for accuracy scoring.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Calls the checker stopped. They never ran, so they are not scored.
    blocked_calls: list[dict[str, Any]] = field(default_factory=list)
    nudged: bool = False


@dataclass
class SessionResult:
    task_id: str
    success: bool | None
    turns: list[TurnMetrics] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    long_context: bool | None = None
    # Accuracy against BFCL ground truth (see a1_agent.scoring).
    scores: dict[str, Any] | None = None
    # Why a custom success_check passed or failed, when it reports that.
    success_check_detail: dict[str, Any] | None = None
    teacher_forced: bool = False
    seed: int | None = None
    policy: OutputPolicy = field(default_factory=OutputPolicy)
    wall_ms: float | None = None


class AgentHarness:
    def __init__(
        self,
        client: LlamaServerClient,
        backends: list[str],
        *,
        long_context: bool = True,
        put_schemas_in_system: bool = True,
        pass_tools_api: bool = True,
        tool_choice: str | None = "auto",
        max_tool_iters: int = 8,
        policy: OutputPolicy | None = None,
        rules: bool = False,
        checker: bool = False,
        nudge: bool = False,
    ) -> None:
        self.client = client
        self.backends = backends
        self.long_context = long_context
        self.put_schemas_in_system = put_schemas_in_system
        self.pass_tools_api = pass_tools_api
        self.tool_choice = tool_choice
        self.max_tool_iters = max_tool_iters
        self.policy = policy or OutputPolicy()
        self.checker = checker
        self.nudge = nudge
        self.last_check_detail: dict[str, Any] | None = None
        self._orders_before_final: dict[Any, Any] | None = None

        self.docs = load_bfcl_tool_docs(backends)
        self.openai_tools = tools_as_openai(self.docs)
        self.schemas_by_name = {d["name"]: d for d in self.docs}
        self.allowed_names = set(self.schemas_by_name)
        self.system_prompt = (
            schemas_system_prompt(self.docs)
            if put_schemas_in_system
            else "You are a tool-calling agent. Use the provided tools."
        )
        if not pass_tools_api:
            self.system_prompt += (
                '\nFor each call write <tool_call>{"name":"TOOL_NAME","arguments":{}}</tool_call>.'
                ' Replace TOOL_NAME and supply the required arguments. Wait for the tool result.'
            )
        if rules:
            self.system_prompt += "\n" + RULES
        # Per-backend OpenAI tool lists (API can expose only involved backends).
        self._tools_by_backend = {
            backend: tools_as_openai(load_bfcl_tool_docs([backend]))
            for backend in backends
        }

    def _tools_for_task(self, involved_classes: list[str]) -> list[dict[str, Any]] | None:
        if not self.pass_tools_api:
            return None
        tools: list[dict[str, Any]] = []
        for cls in involved_classes:
            tools.extend(self._tools_by_backend.get(cls, []))
        return tools or self.openai_tools

    def _runtime(self, task: dict) -> ToolRuntime:
        return ToolRuntime(
            task.get("initial_config") or {},
            task["involved_classes"],
            test_entry_id=task["id"],
            long_context=self.long_context,
        )

    def run_task(
        self, task: dict[str, Any], *, teacher_forced: bool = False, only_turn: int | None = None,
        on_step: Callable[[TurnMetrics, dict], None] | None = None,
    ) -> SessionResult:
        if only_turn is not None and not teacher_forced:
            raise ValueError("A single turn needs the reference history before it")
        if teacher_forced and not task.get("ground_truth"):
            raise ValueError("Isolated-turn evaluation requires ground truth")
        task_id = task["id"]
        runtime = self._runtime(task)
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        turns: list[TurnMetrics] = []
        prev_prompt_tokens = None
        previous_render = None
        tools = self._tools_for_task(task["involved_classes"])
        if teacher_forced and (self.checker or self.nudge):
            raise ValueError("The checker follows a whole session, not isolated turns")
        checker = CallChecker()

        self.last_check_detail = None
        self._orders_before_final = None
        try:
            for turn_index, user_bundle in enumerate(task["question"]):
                if only_turn is not None and turn_index != only_turn:
                    continue
                if teacher_forced and turn_index:
                    # Discard the prediction and its side effects before the next turn.
                    runtime.close()
                    runtime = self._runtime(task)
                    messages = messages[:1]
                    for prior in range(turn_index):
                        messages.extend(replay_turn(
                            runtime, task, prior, self.schemas_by_name, self.policy
                        ))
                    prev_prompt_tokens = None
                    previous_render = None
                self._snapshot_orders(task, runtime, turn_index)
                # BFCL stores each user turn as a list of message dicts.
                for user_msg in user_bundle:
                    messages.append(
                        {"role": user_msg["role"], "content": user_msg["content"]}
                    )
                checker.new_turn(" ".join(m.get("content") or "" for m in user_bundle))
                called = nudged = reminded = force_call = False
                stopped: list[str] = []  # tools the checker blocked that have not run since
                user_chars = sum(len(m.get("content") or "") for m in user_bundle)

                for _ in range(self.max_tool_iters):
                    resp = self.client.chat(
                        messages,
                        tools=tools,
                        tool_choice=("required" if force_call else self.tool_choice) if tools else None,
                    )
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    rendered = resp.get("rendered_prompt")
                    preserved = None
                    if previous_render is not None and rendered is not None:
                        preserved = rendered[:len(previous_render)] == previous_render
                    previous_render = rendered
                    message = resp["message"]
                    messages.append(message)

                    usage = resp.get("usage") or {}
                    timings = resp.get("timings") or {}
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get("completion_tokens")
                    # llama-server reports how many prompt tokens it actually
                    # evaluated (prompt_n) and how many came from its prefix
                    # cache (cache_n). With cache_prompt off, prompt_n is the
                    # whole prompt. Fall back to prompt_tokens on servers that
                    # do not send timings.
                    tokens_reprocessed = timings.get("prompt_n")
                    if tokens_reprocessed is None:
                        tokens_reprocessed = prompt_tokens
                    tokens_cached = timings.get("cache_n")
                    tokens_sent_est = (
                        None
                        if prompt_tokens is None
                        else max(prompt_tokens - (prev_prompt_tokens or 0), 0)
                    )

                    prefill_ms = None
                    decode_ms = None
                    if "prompt_ms" in timings:
                        prefill_ms = float(timings["prompt_ms"])
                    if "predicted_ms" in timings:
                        decode_ms = float(timings["predicted_ms"])

                    calls = parse_tool_calls(message)
                    validity = [
                        validate_call(c, self.allowed_names, self.schemas_by_name)
                        for c in calls
                    ]
                    if on_step is None and calls:
                        print(
                            f"  turn {turn_index}: tool_calls="
                            f"{[c.get('name') for c in calls]}",
                            flush=True,
                        )
                    elif on_step is None:
                        preview = (message.get("content") or "")[:160].replace("\n", " ")
                        print(
                            f"  turn {turn_index}: no tool_calls "
                            f"content_preview={preview!r}",
                            flush=True,
                        )

                    tool_ms = None
                    raw_chars = sent_chars = 0
                    ran: list[dict[str, Any]] = []
                    blocked: list[dict[str, Any]] = []
                    called = called or bool(calls)
                    empty = not calls and not (message.get("content") or "").strip()
                    remind_now = self.nudge and not calls and bool(stopped) and not reminded
                    nudge_now = self.nudge and not nudged and not remind_now and (empty or not called)
                    if calls:
                        t0 = time.perf_counter()
                        # One at a time, so a later call can use an earlier result.
                        for call in calls:
                            reason = checker.problem(call) if self.checker else None
                            if reason:
                                blocked.append({"name": call["name"], "arguments": call.get("arguments") or {},
                                                "reason": reason})
                                result = json.dumps({"error": reason})
                                if not checker.already_done(call):
                                    stopped.append(call["name"])
                            else:
                                result = runtime.execute([call])[0]
                                ran.append(call)
                                stopped = [tool for tool in stopped if tool != call["name"]]
                            text = self.policy.render(call["name"], result)
                            if not reason:
                                checker.record(call, text)
                            raw_chars += len(result)
                            sent_chars += len(text)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id") or call["name"],
                                    "content": text,
                                }
                            )
                        tool_ms = (time.perf_counter() - t0) * 1000.0

                    turns.append(
                        TurnMetrics(
                            turn_index=turn_index,
                            user_chars=user_chars,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            tokens_sent_est=tokens_sent_est,
                            tokens_reprocessed=tokens_reprocessed,
                            prefill_ms=prefill_ms,
                            decode_ms=decode_ms,
                            tool_ms=tool_ms,
                            wall_ms=resp["wall_s"] * 1000.0,
                            n_tool_calls=len(calls),
                            call_validity=validity,
                            cache_prompt=self.client.cache_prompt,
                            tokens_cached=tokens_cached,
                            previous_prompt_tokens=prev_prompt_tokens,
                            template_prefix_preserved=preserved,
                            tool_chars_raw=raw_chars,
                            tool_chars_sent=sent_chars,
                            elapsed_ms=elapsed_ms,
                            tool_calls=[
                                {
                                    "name": c.get("name"),
                                    "arguments": c.get("arguments") or {},
                                }
                                for c in ran
                            ],
                            blocked_calls=blocked,
                            nudged=nudge_now or remind_now,
                        )
                    )

                    prev_prompt_tokens = prompt_tokens
                    if on_step is not None:
                        on_step(turns[-1], message)
                    if remind_now:
                        reminded = force_call = True
                        messages.append({"role": "user", "content": UNFINISHED.format(tool=stopped[-1])})
                        continue
                    if nudge_now:
                        nudged, force_call = True, not called
                        messages.append({"role": "user", "content": EMPTY_NUDGE if empty else NUDGE})
                        continue
                    force_call = False
                    if not calls:
                        break
                    # Continue the inner loop so the model can chain tools
                    # within the same user turn.

            wall_ms = (time.perf_counter() - started) * 1000
            scores = self._score(task, turns, teacher_forced)
            success = None if teacher_forced else self._check_success(task, runtime, turns)
            if not teacher_forced and success is None and scores and scores.get("scored"):
                # BFCL tasks have no custom check: use BFCL's state-based
                # session success instead of leaving it null.
                success = bool(scores["session_success"])
            return SessionResult(
                task_id=task_id,
                success=success,
                turns=turns,
                messages=messages,
                long_context=self.long_context,
                scores=scores,
                success_check_detail=self.last_check_detail,
                teacher_forced=teacher_forced, seed=getattr(self.client, "seed", None),
                policy=self.policy, wall_ms=wall_ms,
            )
        except Exception as exc:  # noqa: BLE001 - harness must keep going
            return SessionResult(
                task_id=task_id,
                success=False,
                turns=turns,
                messages=messages,
                error=str(exc),
                long_context=self.long_context,
                teacher_forced=teacher_forced, seed=getattr(self.client, "seed", None),
                policy=self.policy, wall_ms=(time.perf_counter() - started) * 1000,
            )
        finally:
            # A rerun of the same task must start from the initial state.
            runtime.close()

    def _score(
        self, task: dict[str, Any], turns: list[TurnMetrics], teacher_forced: bool
    ) -> dict[str, Any] | None:
        if not task.get("ground_truth"):
            return None
        try:
            decoded = decode_turns(
                [asdict(t) for t in turns], len(task["question"])
            )
            scorer = score_isolated_turns if teacher_forced else score_session
            return scorer(task, decoded, long_context=self.long_context)
        except Exception as exc:  # noqa: BLE001 - scoring must not kill a run
            return {"scored": False, "reason": f"scoring error: {exc}"}

    def _snapshot_orders(
        self, task: dict[str, Any], runtime: ToolRuntime, turn_index: int
    ) -> None:
        """Keep the orders as they stand when the check's final turn starts."""
        check = task.get("success_check") or {}
        if check.get("type") != "early_detail_used":
            return
        if turn_index != int(check["final_turn"]):
            return
        bot = runtime.instances.get("TradingBot")
        self._orders_before_final = (
            copy.deepcopy(bot.orders) if bot is not None else initial_orders(task)
        )

    def _check_success(
        self,
        task: dict[str, Any],
        runtime: ToolRuntime,
        turns: list[TurnMetrics],
    ) -> bool | None:
        check = task.get("success_check")
        if not check:
            return None
        kind = check.get("type")
        if kind == "account_balance_equals":
            bot = runtime.instances.get("TradingBot")
            if bot is None:
                return False
            expected = float(check["value"])
            actual = float(bot.account_info.get("balance", 0.0))
            return abs(actual - expected) < 1e-6
        if kind == "watchlist_contains":
            bot = runtime.instances.get("TradingBot")
            if bot is None:
                return False
            return check["symbol"] in list(getattr(bot, "watch_list", []) or [])
        if kind == "early_detail_used":
            verdict = check_early_detail_used(
                check,
                [asdict(t) for t in turns],
                runtime.instances.get("TradingBot"),
                self._orders_before_final
                if self._orders_before_final is not None
                else initial_orders(task),
            )
            self.last_check_detail = verdict
            return verdict["passed"]
        return None


def _session_latency_summary(turns: list[TurnMetrics]) -> dict[str, float | int | None]:
    if not turns:
        return {
            "first_request_ms": None,
            "session_wall_ms": None,
            "prefill_ms_total": None,
            "decode_ms_total": None,
        }
    prefill = [t.prefill_ms for t in turns if t.prefill_ms is not None]
    decode = [t.decode_ms for t in turns if t.decode_ms is not None]
    return {
        "first_request_ms": turns[0].wall_ms,
        "session_wall_ms": sum(t.wall_ms for t in turns),
        "prefill_ms_total": sum(prefill) if prefill else None,
        "decode_ms_total": sum(decode) if decode else None,
    }


def write_session_log(result: SessionResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    comparisons = [
        (t.tokens_cached, t.previous_prompt_tokens) for t in result.turns
        if t.cache_prompt and t.previous_prompt_tokens is not None and t.tokens_cached is not None
    ]
    final_tokens = result.turns[-1].prompt_tokens if result.turns else None
    payload = {
        "task_id": result.task_id,
        "seed": result.seed,
        "teacher_forced": result.teacher_forced,
        "context_policy": asdict(result.policy),
        "wall_ms": result.wall_ms,
        "first_call_ms": next((t.elapsed_ms for t in result.turns if t.n_tool_calls), None),
        "final_prompt_tokens": final_tokens,
        "in_target_band": 16384 <= final_tokens <= 32768 if final_tokens is not None and not result.error else None,
        "cache_check": {
            "rendered_pairs": sum(t.template_prefix_preserved is not None for t in result.turns),
            "rewritten_prefixes": sum(t.template_prefix_preserved is False for t in result.turns),
            "compared": len(comparisons),
            "exact": sum(cached == prior for cached, prior in comparisons),
            "covered": sum(cached >= prior for cached, prior in comparisons),
            "shortfall_tokens": sum(max(0, prior - cached) for cached, prior in comparisons),
        },
        "success": result.success,
        "error": result.error,
        "long_context": result.long_context,
        "scores": result.scores,
        "success_check_detail": result.success_check_detail,
        "turns": [asdict(t) for t in result.turns],
        "n_messages": len(result.messages),
        **_session_latency_summary(result.turns),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
