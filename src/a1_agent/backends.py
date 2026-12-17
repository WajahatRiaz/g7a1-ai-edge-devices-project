"""Execute tool calls against BFCL multi-turn backends in long-context mode."""

from __future__ import annotations

import keyword
import re
import uuid
from functools import lru_cache
from typing import Any

from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
    execute_multi_turn_func_call,
)
from a1_agent.schemas import load_bfcl_tool_docs


@lru_cache(maxsize=1)
def _tool_names() -> set[str]:
    return {doc["name"] for doc in load_bfcl_tool_docs(["TradingBot", "MessageAPI"])}


def format_python_call(name: str, arguments: dict[str, Any] | None) -> str:
    """Turn a parsed tool call into the BFCL `name(arg=...)` string form.

    BFCL runs this string with Python's eval, so values are written as Python
    literals (repr). JSON would write True/False/None as true/false/null,
    which Python cannot evaluate. A key that is not a plain identifier (for
    example `from` or `a-b`) is passed as `**{'key': value}`, so the call is
    still valid Python and the key is never evaluated as code; the tool then
    rejects the unknown argument as an execution error, as before.
    """
    arguments = arguments or {}
    parts = []
    odd: dict[str, Any] = {}
    for key, value in arguments.items():
        key = str(key)
        if key.isidentifier() and not keyword.iskeyword(key):
            parts.append(f"{key}={value!r}")
        else:
            odd[key] = value
    if odd:
        parts.append(f"**{odd!r}")
    return f"{name}({', '.join(parts)})"


def format_tool_call(call: dict) -> str:
    # BFCL evaluates the string. Never interpolate an arbitrary model-supplied name.
    name = call["name"]
    if not isinstance(name, str) or name not in _tool_names():
        return "unknown_tool()"
    return format_python_call(name, call.get("arguments"))


def drop_cached_instances(model_name: str) -> None:
    """Forget the backend objects BFCL cached for one model name.

    BFCL keeps each backend instance in a module global named after the model
    name, the task id and the class, and reuses it on the next call with the
    same names. Dropping them makes the next session start from the task's
    initial state.
    """
    prefix = re.sub(r"[-./:]", "_", model_name) + "_"
    namespace = vars(multi_turn_utils)
    for key in [k for k in namespace if k.startswith(prefix)]:
        del namespace[key]


class ToolRuntime:
    """Stateful wrapper around BFCL's multi-turn executor.

    Each runtime gets its own model name by default, so two sessions of the
    same task in one process do not share backend state. Call close() when
    the session is over.
    """

    def __init__(
        self,
        initial_config: dict[str, Any],
        involved_classes: list[str],
        *,
        model_name: str | None = None,
        test_entry_id: str = "session",
        long_context: bool = True,
    ) -> None:
        self.initial_config = initial_config
        self.involved_classes = involved_classes
        self.model_name = model_name or f"local_{uuid.uuid4().hex}"
        self.test_entry_id = test_entry_id
        self.long_context = long_context
        self._instances: dict[str, Any] = {}

    def execute(self, calls: list[dict[str, Any]]) -> list[str]:
        call_strings = [format_tool_call(call) for call in calls]
        results, instances = execute_multi_turn_func_call(
            call_strings,
            self.initial_config,
            self.involved_classes,
            model_name=self.model_name,
            test_entry_id=self.test_entry_id,
            long_context=self.long_context,
        )
        self._instances = instances
        return results

    @property
    def instances(self) -> dict[str, Any]:
        return self._instances

    def close(self) -> None:
        drop_cached_instances(self.model_name)
