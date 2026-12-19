"""Multi-turn agent loop with per-turn metric logging."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from a1_agent.backends import ToolRuntime
from a1_agent.client import LlamaServerClient
from a1_agent.parse import parse_tool_calls, validate_call
from a1_agent.scoring import (
    check_early_detail_used,
    decode_turns,
    initial_orders,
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
    # The parsed calls with their arguments, needed for accuracy scoring.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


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
    ) -> None:
        self.client = client
        self.backends = backends
        self.long_context = long_context
        self.put_schemas_in_system = put_schemas_in_system
        self.pass_tools_api = pass_tools_api
        self.tool_choice = tool_choice
        self.max_tool_iters = max_tool_iters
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

    def run_task(self, task: dict[str, Any]) -> SessionResult:
        task_id = task["id"]
        runtime = ToolRuntime(
            task.get("initial_config") or {},
            task["involved_classes"],
            test_entry_id=task_id,
            long_context=self.long_context,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        turns: list[TurnMetrics] = []
        prev_prompt_tokens = 0
        tools = self._tools_for_task(task["involved_classes"])

        self.last_check_detail = None
        self._orders_before_final = None
        try:
            for turn_index, user_bundle in enumerate(task["question"]):
                self._snapshot_orders(task, runtime, turn_index)
                # BFCL stores each user turn as a list of message dicts.
                for user_msg in user_bundle:
                    messages.append(
                        {"role": user_msg["role"], "content": user_msg["content"]}
                    )
                user_chars = sum(len(m.get("content") or "") for m in user_bundle)

                for _ in range(self.max_tool_iters):
                    resp = self.client.chat(
                        messages,
                        tools=tools,
                        tool_choice=self.tool_choice if tools else None,
                    )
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
                        else max(prompt_tokens - prev_prompt_tokens, 0)
                    )
                    if prompt_tokens is not None:
                        prev_prompt_tokens = prompt_tokens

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
                    if calls:
                        print(
                            f"  turn {turn_index}: tool_calls="
                            f"{[c.get('name') for c in calls]}",
                            flush=True,
                        )
                    else:
                        preview = (message.get("content") or "")[:160].replace("\n", " ")
                        print(
                            f"  turn {turn_index}: no tool_calls "
                            f"content_preview={preview!r}",
                            flush=True,
                        )

                    tool_ms = None
                    if calls:
                        t0 = time.perf_counter()
                        results = runtime.execute(calls)
                        tool_ms = (time.perf_counter() - t0) * 1000.0
                        for call, result in zip(calls, results):
                            # Keep long dumps out of the next prompt if they would
                            # explode the context; still execute for side effects.
                            text = (
                                result
                                if isinstance(result, str)
                                else json.dumps(result)
                            )
                            if len(text) > 12000:
                                text = (
                                    text[:12000]
                                    + f"\n...[truncated {len(text) - 12000} chars]"
                                )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id") or call["name"],
                                    "content": text,
                                }
                            )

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
                            tool_calls=[
                                {
                                    "name": c.get("name"),
                                    "arguments": c.get("arguments") or {},
                                }
                                for c in calls
                            ],
                        )
                    )

                    if not calls:
                        break
                    # Continue the inner loop so the model can chain tools
                    # within the same user turn.

            scores = self._score(task, turns)
            success = self._check_success(task, runtime, turns)
            if success is None and scores and scores.get("scored"):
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
            )
        except Exception as exc:  # noqa: BLE001 - harness must keep going
            return SessionResult(
                task_id=task_id,
                success=False,
                turns=turns,
                messages=messages,
                error=str(exc),
                long_context=self.long_context,
            )
        finally:
            # A rerun of the same task must start from the initial state.
            runtime.close()

    def _score(
        self, task: dict[str, Any], turns: list[TurnMetrics]
    ) -> dict[str, Any] | None:
        if not task.get("ground_truth"):
            return None
        try:
            decoded = decode_turns(
                [asdict(t) for t in turns], len(task["question"])
            )
            return score_session(task, decoded, long_context=self.long_context)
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
            "first_call_ms": None,
            "session_wall_ms": None,
            "prefill_ms_total": None,
            "decode_ms_total": None,
        }
    prefill = [t.prefill_ms for t in turns if t.prefill_ms is not None]
    decode = [t.decode_ms for t in turns if t.decode_ms is not None]
    return {
        "first_call_ms": turns[0].wall_ms,
        "session_wall_ms": sum(t.wall_ms for t in turns),
        "prefill_ms_total": sum(prefill) if prefill else None,
        "decode_ms_total": sum(decode) if decode else None,
    }


def write_session_log(result: SessionResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": result.task_id,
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
