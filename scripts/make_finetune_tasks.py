"""Write new practice conversations for fine-tuning, with reference calls the simulator accepts.

Nothing is copied from the train or test tasks: prices, IDs, names and wording are random.
Any request that shares a long phrase with a train or test task is dropped, so both stay
usable for measuring. BFCL's simulator runs every reference call before a task is kept.
"""

import argparse
import copy
import json
import random
import re
from pathlib import Path

from run_harness import ROOT, load_jsonl

from a1_agent.backends import ToolRuntime
from a1_agent.schemas import load_bfcl_tool_docs

COMPANIES = {"AAPL": "Apple", "GOOG": "Google", "TSLA": "Tesla", "MSFT": "Microsoft", "NVDA": "Nvidia",
             "ZETA": "Zeta Corp", "ALPH": "Alpha Tech", "OMEG": "Omega Industries", "QUAS": "Quasar Ltd.",
             "NEPT": "Neptune Systems", "SYNX": "Synex Solutions", "AMZN": "Amazon"}
PEOPLE = ["Priya", "Marco", "Lena", "Omar", "Hana", "Victor", "Nadia", "Felix", "Grace", "Ibrahim", "Tomas", "Yuki"]
NOTES = ["The report is ready for you.", "Can we talk at noon?", "I moved my savings today!", "Please check the new numbers.",
         "Thanks for the tip, it helped.", "Let's review the plan on Friday.", "I'm out of the market for now.",
         "Is the meeting still on?", "All done here.", "Keep an eye on tech this week."]
OPEN = ["", "", "", "Hi! ", "Quick one: ", "Okay, ", "Good morning. ", "I've been reading the news all day. ",
        "I have a few minutes before work. ", "Markets look lively today. ", "Thanks. ", "Next, "]
CLOSE = ["", "", "", "", " Thanks!", " I'd like to get this sorted soon.", " Let me know how it goes.", " Appreciate it."]
SAY = {
    "watch_add": ["Put {s} on my watchlist.", "Please start tracking {s} for me on the watchlist.", "Add {s} to the stocks I watch.",
                  "I want {s} on my watchlist from now on.", "Could you add {s} to my watchlist?"],
    "watch_add_show": ["Add {s} to my watchlist, then show me the whole list.", "Put {s} on the watchlist and read the list back to me.",
                       "Track {s} on my watchlist, and after that tell me everything on it."],
    "watch_remove": ["Take {s} off my watchlist.", "Please drop {s} from the stocks I watch.", "I no longer want {s} on my watchlist. Remove it."],
    "watch_show": ["What's on my watchlist?", "Show me the stocks I'm watching.", "Read me my watchlist.", "Which symbols do I track right now?"],
    "info": ["How is {s} trading?", "What does {s} cost right now?", "Give me the numbers on {s}.", "Look up {s} and tell me its price and volume.",
             "I'm curious about {s}. What are its stats today?"],
    "buy_market": ["Buy {n} shares of {s} at the market price.", "Get me {n} {s} shares at whatever it trades for now.",
                   "Pick up {n} shares of {s} at today's going rate.", "Please purchase {n} {s} shares at the current price.",
                   "I'd like {n} shares of {s}. Pay the live market price.", "Order {n} shares of {s} at its present price."],
    "sell_market": ["Sell {n} shares of {s} at the market price.", "Put in a sell order for {n} {s} shares at the current price."],
    "buy_that": ["Buy {n} shares of it at the current price.", "Good. Get me {n} shares of that one at market price.",
                 "Let's go for {n} shares of that stock at the going rate."],
    "buy_named": ["Buy {n} shares of {s} at ${p} each.", "Place a buy order for {n} {s} shares at {p} dollars per share.",
                  "I only want {s} at ${p}. Put in an order for {n} shares at that price.", "Order {n} shares of {s}, price {p} USD per share."],
    "order_new": ["Show me the details of that order.", "Pull up the order you just placed.", "What does the order look like in the system?",
                  "Can you give me the full record for that new order?", "Check the order we just made and tell me its status."],
    "order_last": ["What was my latest order? I need the details.", "Look up my most recent order, I don't have its number.",
                   "Find my last order and show me everything on it."],
    "order_id": ["Show me order {o}.", "What's the status of order {o}?", "I need the details of order number {o}."],
    "cancel_new": ["Cancel that order.", "I changed my mind, cancel the order we just placed.", "Please call off that order."],
    "cancel_id": ["Cancel order {o}.", "Please cancel order number {o} for me."],
    "account": ["What's my balance?", "Show me my account details.", "How much money is in my account, and which card is linked?"],
    "account_buy": ["Check my balance, then buy {n} shares of {s} at the market price.", "Tell me what's in my account and then get {n} {s} shares at the current price."],
    "fund": ["Deposit ${a} into my account.", "Add {a} dollars to my trading account.", "Top up my account with ${a}."],
    "withdraw": ["Check my account, then take ${a} out.", "Look at my balance and then withdraw ${a}."],
    "sector": ["Which {k} stocks can I trade?", "List the stocks in the {k} sector.", "Show me what's available in {k}."],
    "sector_add": ["List the {k} stocks, then add {x} and {y} to my watchlist."],
    "send_name": ["Send {w} this message: '{m}'", "Message {w} and say '{m}'", "Let {w} know: '{m}'", "Write '{m}' to {w} for me."],
    "send_id": ["Send '{m}' to user ID {u}.", "Message {u} with the text '{m}'"],
    "login_send": ["Log in to messages as {v} and send '{m}' to {u}.", "Sign me in as user {v}, then message {u}: '{m}'"],
    "sent": ["Show me the messages I've sent.", "What messages have I sent so far?"],
    "unsend": ["Delete the last message I sent to {u}.", "Take back my latest message to user {u}."],
    "logout": ["Log me out of the trading system.", "I'm done, sign me out of trading."],
}


class Session:
    def __init__(self, rng):
        self.rng = rng
        self.stocks = {s: {"price": round(rng.choice([rng.uniform(8, 90), rng.uniform(90, 900), rng.uniform(900, 3200)]), 2),
                           "percent_change": round(rng.uniform(-3, 3), 2), "volume": round(rng.uniform(.3, 5), 3)}
                       for s in COMPANIES}
        for info in self.stocks.values():
            info["MA(5)"] = round(info["price"] * rng.uniform(.98, 1.02), 2)
            info["MA(20)"] = round(info["price"] * rng.uniform(.96, 1.04), 2)
        self.watch = rng.sample(list(COMPANIES), rng.randint(1, 3))
        first = rng.randint(10000, 80000)
        self.old = [first, first + rng.randint(1, 60)]
        self.counter = self.old[1] + rng.randint(1, 60)
        a, b = rng.sample(list(COMPANIES), 2)
        self.orders = {str(i): {"id": i, "order_type": rng.choice(["Buy", "Sell"]), "symbol": s, "price": self.stocks[s]["price"],
                                "amount": rng.randint(1, 40), "status": state}
                       for i, s, state in zip(self.old, (a, b), ("Completed", "Pending"))}
        self.names = rng.sample(PEOPLE, 4)
        start = rng.randint(1, 60)
        self.users = {n: f"USR{start + i:03d}" for i, n in enumerate(self.names)}
        self.me = self.users[self.names[0]]
        self.balance = float(rng.randint(400, 900) * 1000)
        self.last_stock = self.new_order = self.sent_to = None
        self.open = {self.old[1]}

    def config(self):
        return {"TradingBot": {"orders": self.orders, "account_info": {
                    "account_id": self.rng.randint(10000, 99999), "balance": self.balance,
                    "binding_card": self.rng.randint(10**15, 10**16 - 1)},
                    "authenticated": True, "market_status": "Open", "order_counter": self.counter, "stocks": self.stocks,
                    "watch_list": list(self.watch), "transaction_history": []},
                "MessageAPI": {"user_count": 4, "user_map": self.users, "inbox": [{self.users[self.names[1]]: "Welcome aboard."}],
                               "message_count": 1, "current_user": self.me}}

    def turn(self, kind):
        """The reference calls for one request and the words to fill in, or None if it makes no sense now."""
        rng = self.rng
        stock = rng.choice(list(COMPANIES))
        outside = [s for s in COMPANIES if s not in self.watch]
        if kind in {"watch_add", "watch_add_show"}:
            stock = rng.choice(outside)
        if kind == "watch_remove":
            if not self.watch:
                return None
            stock = rng.choice(self.watch)
        named_company = rng.random() < .6
        price, n = self.stocks[stock]["price"], rng.choice([5, 10, 12, 20, 25, 30, 40, 50, 60, 75])
        # Companies are named more often than symbols, because the lookup is what has to be learned.
        words = {"s": COMPANIES[stock] if named_company else stock, "n": n}
        # The references include the lookups the prompt rules ask for.
        find = [f"get_symbol_by_name(name={COMPANIES[stock]!r})"] * named_company
        info, buy = f"get_stock_info(symbol={stock!r})", f"place_order(order_type='Buy',symbol={stock!r},price={price},amount={n})"
        person = rng.choice(self.names[1:])
        words |= {"w": person, "u": self.users[person], "v": self.me, "m": rng.choice(NOTES)}
        send = f"send_message(receiver_id={words['u']!r},message={words['m']!r})"

        def placed():
            self.new_order, self.counter = self.counter, self.counter + 1
            self.open.add(self.new_order)
            self.last_stock = None

        if kind in {"watch_add", "watch_add_show"}:
            self.watch.append(stock)
            return words, find + [f"add_to_watchlist(stock={stock!r})"] + ["get_watchlist()"] * (kind == "watch_add_show")
        if kind == "watch_remove":
            self.watch.remove(stock)
            return words, find + [f"remove_stock_from_watchlist(symbol={stock!r})"]
        if kind == "watch_show":
            return words, ["get_watchlist()"]
        if kind == "info":
            self.last_stock = stock
            return words, find + [info]
        if kind in {"buy_market", "account_buy"}:
            placed()
            return words, ["get_account_info()"] * (kind == "account_buy") + find + [info, buy]
        if kind == "sell_market":
            placed()
            return words, find + [info, buy.replace("'Buy'", "'Sell'")]
        if kind == "buy_that":
            if not self.last_stock:
                return None
            stock = self.last_stock
            placed()
            return words, [f"place_order(order_type='Buy',symbol={stock!r},price={self.stocks[stock]['price']},amount={n})"]
        if kind == "buy_named":
            named = round(price * rng.uniform(.8, .99), rng.choice([0, 1, 2]))
            named = int(named) if named == int(named) else named
            placed()
            return words | {"p": named}, find + [f"place_order(order_type='Buy',symbol={stock!r},price={named},amount={n})"]
        if kind in {"order_new", "cancel_new"}:
            if self.new_order not in self.open:
                return None
            if kind == "cancel_new":
                self.open.remove(self.new_order)
            return words, [f"{'cancel_order' if kind == 'cancel_new' else 'get_order_details'}(order_id={self.new_order})"]
        if kind == "order_last":
            return words, ["get_order_history()"] + [f"get_order_details(order_id={self.new_order or self.old[1]})"]
        if kind == "order_id":
            words["o"] = rng.choice(self.old)
            return words, [f"get_order_details(order_id={words['o']})"]
        if kind == "cancel_id":
            if self.old[1] not in self.open:
                return None
            self.open.remove(self.old[1])
            return words | {"o": self.old[1]}, [f"cancel_order(order_id={self.old[1]})"]
        if kind == "account":
            return words, ["get_account_info()"]
        if kind in {"fund", "withdraw"}:
            words["a"] = rng.choice([150, 250, 400, 750, 1200, 2500, 4000])
            return words, ([f"fund_account(amount={words['a']})"] if kind == "fund" else
                           ["get_account_info()", f"withdraw_funds(amount={words['a']})"])
        if kind in {"sector", "sector_add"}:
            words["k"] = "Technology" if kind == "sector_add" else rng.choice(["Technology", "Automobile"])
            calls = [f"get_available_stocks(sector={words['k']!r})"]
            if kind == "sector_add":
                free = [s for s in ("AAPL", "GOOG", "MSFT", "NVDA") if s not in self.watch]
                if len(free) < 2:
                    return None
                words["x"], words["y"] = rng.sample(free, 2)
                self.watch += [words["x"], words["y"]]
                calls += [f"add_to_watchlist(stock={words[k]!r})" for k in "xy"]
            return words, calls
        if kind in {"send_name", "send_id", "login_send"}:
            self.sent_to = words["u"]
            return words, [f"message_login(user_id={self.me!r})"] * (kind == "login_send") + [
                f"get_user_id(user={person!r})"] * (kind == "send_name") + [send]
        if kind == "sent":
            return words, ["view_messages_sent()"]
        if kind == "unsend":
            if not self.sent_to:
                return None
            words["u"], self.sent_to = self.sent_to, None
            return words, [f"delete_message(receiver_id={words['u']!r})"]
        return words, ["trading_logout()"]


WEIGHTS = {"buy_market": 5, "order_new": 5, "watch_add": 3, "watch_add_show": 3, "info": 4, "buy_that": 4, "buy_named": 3,
           "order_last": 3, "send_name": 4, "withdraw": 2, "account_buy": 2}


def shingles(text, size=6):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


def make(rng, number):
    session = Session(rng)
    config = copy.deepcopy(session.config())
    kinds = [k for k in SAY if k != "logout"]
    questions, truth, used = [], [], []
    length = rng.randint(3, 5)
    while len(questions) < length:
        last = used[-1] if used else ""
        follow = {"info": ["buy_that"], "buy_market": ["order_new", "cancel_new"], "buy_named": ["order_new", "cancel_new"],
                  "buy_that": ["order_new"], "account_buy": ["order_new"], "send_name": ["sent", "unsend"]}.get(last, [])
        if follow and rng.random() < .6:
            kind = rng.choice(follow)
        elif len(questions) == length - 1 and rng.random() < .06:
            kind = "logout"
        else:
            kind = rng.choices(kinds, [WEIGHTS.get(k, 1) for k in kinds])[0]
        if kind in used:
            continue
        step = session.turn(kind)
        if step is None:
            continue
        words, calls = step
        text = rng.choice(OPEN) + rng.choice(SAY[kind]).format(**words) + rng.choice(CLOSE)
        questions.append([{"role": "user", "content": text}])
        truth.append(calls)
        used.append(kind)
    return {"id": f"finetune_{number:04d}", "source": "generated", "question": questions, "initial_config": config,
            "involved_classes": ["MessageAPI", "TradingBot"], "ground_truth": truth, "kinds": used}


def accepted(task):
    """Every reference call must run without an error."""
    runtime = ToolRuntime(task["initial_config"], task["involved_classes"], test_entry_id=task["id"])
    try:
        for calls in task["ground_truth"]:
            for call in calls:
                name, _, rest = call.partition("(")
                args = eval(f"dict({rest}", {"__builtins__": {}}, {"dict": dict})  # our own text, written above
                if "error" in runtime.execute([{"name": name, "arguments": args}])[0][:12].lower():
                    return False
        return True
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=ROOT / "data/tasks/finetune.jsonl")
    args = parser.parse_args()
    load_bfcl_tool_docs(["MessageAPI", "TradingBot"])
    held_out = set()
    for split in ("train", "test", "long_extra", "demo_live"):
        for task in load_jsonl(ROOT / f"data/tasks/{split}.jsonl"):
            for bundle in task["question"]:
                held_out |= shingles(" ".join(m["content"] for m in bundle))
    rng, tasks, close, refused = random.Random(args.seed), [], 0, 0
    while len(tasks) < args.count:
        task = make(rng, len(tasks))
        if any(shingles(b[0]["content"]) & held_out for b in task["question"]):
            close += 1
        elif not accepted(task):
            refused += 1
        else:
            tasks.append(task)
    args.out.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    print(f"{len(tasks)} tasks, {sum(len(t['question']) for t in tasks)} turns; dropped {close} too close to held-out "
          f"tasks and {refused} the simulator refused")


if __name__ == "__main__":
    main()
