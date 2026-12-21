"""Check the model's calls before they run, using only the conversation so far.

The checker never sees the reference answers. It blocks a call that uses a made-up
value or a name where an identifier is needed, and tells the model what to do instead.
A blocked call does not run. The same call is blocked once at most, so the model can insist.
"""

from __future__ import annotations

import json
import re
from typing import Any

RULES = """
Rules:
- If the user names a price for an order, use that price. To buy or sell at the current or market price, first call get_stock_info for the symbol, then call place_order with exactly the price it returned. If the price is already shown earlier in this conversation, reuse it.
- Stock tools need a ticker symbol. If the user gives a company name, call get_symbol_by_name first.
- To show the details of an order, call get_order_details, also for an order you just placed. If you do not know the order ID, call get_order_history first, then get_order_details.
- To message a person, call get_user_id with their name, then send_message with that ID. Send quoted text exactly as written, with its punctuation.
- To log in as a user ID for messages, call message_login. Before withdrawing money, call get_account_info.
- Do every part of the request before you reply, and no actions the user did not ask for. Never guess a price, symbol or ID."""

NUDGE = "You replied without calling a tool. Call the tool that my last request needs, then answer from its result."
EMPTY_NUDGE = "Your reply was empty. Finish my last request: call the next tool it needs, or give the answer."
UNFINISHED = "The {tool} call was stopped and has not been done yet. Correct it and call {tool} again now."
STOCK_TOOLS = {"get_stock_info": "symbol", "place_order": "symbol", "add_to_watchlist": "stock",
               "remove_stock_from_watchlist": "symbol"}
ORDER_TOOLS = {"get_order_details", "cancel_order"}


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class CallChecker:
    def __init__(self) -> None:
        self.user = ""
        self.turn = ""
        self.symbols: list[str] = []
        self.results = ""
        self.prices: dict[str, set[float]] = {}
        self.blocked: set[str] = set()
        self.placed: set[str] = set()

    def new_turn(self, text: str) -> None:
        self.user += "\n" + text
        self.turn = text
        self.placed = set()

    def record(self, call: dict, text: str) -> None:
        """Remember what a tool returned, as the model saw it."""
        self.results += "\n" + text
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "error" not in data:
            args = call.get("arguments") or {}
            price = _number(data.get("price"))
            if call["name"] in {"get_stock_info", "get_order_details"} and price is not None:
                self.prices.setdefault(str(args.get("symbol") or data.get("symbol")), set()).add(price)
            if call["name"] == "get_symbol_by_name" and re.fullmatch(r"[A-Z]{1,5}", str(data.get("symbol"))):
                self.symbols.append(data["symbol"])
            if call["name"] == "place_order":
                self.placed.add(self._key(call))

    @staticmethod
    def _key(call: dict) -> str:
        args = {k: _number(v) if _number(v) is not None else v for k, v in (call.get("arguments") or {}).items()}
        return call["name"] + json.dumps(args, sort_keys=True, default=str)

    def _seen(self, word: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", self.user + self.results) is not None

    def _user_price(self, price: float) -> bool:
        """The user named this price: "$150", "at 150", "price of 150" or "150 dollars"."""
        found = re.findall(r"(?:\$|\bat\s+\$?|\bprice\D{0,20}?)(\d[\d,]*(?:\.\d+)?)", self.user, re.I)
        found += re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(?:dollars|usd|per share|each)", self.user, re.I)
        return any(_number(n.replace(",", "")) == price for n in found)

    def _named_price(self) -> float | None:
        """The one order price this request states, unless it asks for the market price."""
        if re.search(r"\b(?:market|current|prevailing)\b", self.turn, re.I):
            return None
        found = re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:dollars|usd|per share)", self.turn, re.I)
        values = {_number((a or b).replace(",", "")) for a, b in found}
        return values.pop() if len(values) == 1 else None

    def _written(self, name: str) -> str | None:
        """How the user wrote this name, if only the capitals differ."""
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", self.user, re.I)
        return match.group() if name and match and not self._seen(name) else None

    def already_done(self, call: dict) -> bool:
        return call.get("name") == "place_order" and self._key(call) in self.placed

    def problem(self, call: dict) -> str | None:
        """Why the call should not run, or None."""
        name, args = call.get("name"), call.get("arguments") or {}
        key = self._key(call) if name else ""
        if name == "place_order" and key in self.placed:
            return "This exact order was already placed in this turn. Do not place it again."
        if not name or key in self.blocked:
            return None
        text = self._find(name, args)
        if text:
            self.blocked.add(key)
        return text

    def _find(self, name: str, args: dict) -> str | None:
        for tool, key in (("get_user_id", "user"), ("get_symbol_by_name", "name")):
            written = self._written(str(args.get(key, ""))) if name == tool else None
            if written:
                return f"Names are case-sensitive. Call {tool}({key}='{written}')."
        if name in STOCK_TOOLS:
            symbol = str(args.get(STOCK_TOOLS[name], ""))
            if not re.fullmatch(r"[A-Z]{1,5}", symbol) or not self._seen(symbol):
                return (f"'{symbol}' is not a ticker symbol seen in this conversation. Call get_symbol_by_name "
                        "with the company name exactly as the user wrote it, then repeat this call with the symbol."
                        + (f" Symbols looked up so far: {', '.join(self.symbols)}." if self.symbols else ""))
        if name == "place_order":
            symbol, price = str(args.get("symbol")), _number(args.get("price"))
            named = self._named_price()
            if named is not None and price != named:
                return f"The user asked for a price of {named}, not {price}. Use the user's price."
            if price not in self.prices.get(symbol, set()) and not (price is not None and self._user_price(price)):
                known = self.prices.get(symbol)
                if known:
                    return f"The price {price} is wrong. get_stock_info returned {sorted(known)[-1]} for {symbol}."
                return (f"The price {price} was not looked up. Call get_stock_info(symbol='{symbol}') first, "
                        "then place the order with the price it returns.")
        if name in ORDER_TOOLS and not self._seen(str(args.get("order_id"))):
            return "This order ID does not appear in the conversation. Call get_order_history to find it."
        if name == "send_message":
            message = str(args.get("message", ""))
            for quoted in re.findall(r"(?<!\w)['\"](.+?)['\"](?!\w)", self.turn):
                if quoted != message and quoted.strip(" .!?").lower() == message.strip(" .!?").lower():
                    return f"Send the user's text exactly as written: {quoted!r}."
            receiver = str(args.get("receiver_id", ""))
            if not re.search(r"\d", receiver) or not self._seen(receiver):
                return (f"'{receiver}' is not a known user ID. Call get_user_id with the person's name, "
                        "then send the message to the ID it returns.")
        return None
