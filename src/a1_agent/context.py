"""Render tool outputs once, without changing backend state or earlier messages."""

import ast
import json
import re
from dataclasses import dataclass

from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import long_context


def _remove_padding(name: str, text: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # BFCL serializes the long watchlist with Python's list repr.
        if name != "get_watchlist":
            return text
        try:
            # The filler ends with the Ellipsis object, which repr() writes as a
            # bare name that literal_eval rejects. Quoted symbols are untouched.
            data = ast.literal_eval(re.sub(r"(?<=[\[,\s])Ellipsis(?=\s*[\],])", "...", text))
        except (ValueError, SyntaxError):
            return text

    if isinstance(data, dict):
        if name == "get_stock_info":
            for key in ("MA(5)", "MA(20)"):
                if isinstance(data.get(key), list):
                    del data[key]
        elif name == "get_order_details":
            data.pop("metadata", None)
    for tool, key, extension in (
        ("get_watchlist", None, long_context.WATCH_LIST_EXTENSION),
        ("get_transaction_history", "transaction_history", long_context.TRANSACTION_HISTORY_EXTENSION),
        ("get_available_stocks", "stock_list", long_context.TECHNOLOGY_EXTENSION),
        ("get_available_stocks", "stock_list", long_context.AUTOMOBILE_EXTENSION),
    ):
        if name != tool or not extension:
            continue
        items = data.get(key) if key and isinstance(data, dict) else data
        if isinstance(items, list) and items[-len(extension):] == extension:
            del items[-len(extension):]
            break
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=repr)


@dataclass(frozen=True)
class OutputPolicy:
    name: str = "legacy"
    budget: int = 12000

    def __post_init__(self):
        if self.name not in {"legacy", "full", "filter"} or self.budget < 32:
            raise ValueError("Expected legacy/full/filter policy and a budget of at least 32 characters")

    def render(self, tool: str, text: str) -> str:
        if self.name == "full":
            return text
        if self.name == "filter":
            text = _remove_padding(tool, text)
            if len(text) > self.budget:
                marker = "\n...[truncated]"
                return text[:self.budget - len(marker)] + marker
        elif len(text) > self.budget:
            return text[:self.budget] + f"\n...[truncated {len(text) - self.budget} chars]"
        return text
