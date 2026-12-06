#!/usr/bin/env python3
"""Select the BFCL long-context subset, hold out a test split, and add long tasks."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BFCL_DATA = (
    ROOT
    / "third_party"
    / "gorilla"
    / "berkeley-function-call-leaderboard"
    / "bfcl_eval"
    / "data"
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def select_bfcl_tasks(backends: set[str], require: str) -> list[dict]:
    rows = load_jsonl(BFCL_DATA / "BFCL_v4_multi_turn_long_context.json")
    answers = {
        a["id"]: a
        for a in load_jsonl(
            BFCL_DATA / "possible_answer" / "BFCL_v4_multi_turn_long_context.json"
        )
    }
    selected = []
    for row in rows:
        classes = set(row["involved_classes"])
        if not classes <= backends:
            continue
        if require not in classes:
            continue
        entry = {
            "id": row["id"],
            "source": "bfcl_multi_turn_long_context",
            "question": row["question"],
            "initial_config": row["initial_config"],
            "involved_classes": row["involved_classes"],
            "ground_truth": answers.get(row["id"], {}).get("ground_truth"),
            "success_check": None,
            "needs_early_detail": False,
        }
        selected.append(entry)
    return selected


def make_long_extra_tasks() -> list[dict]:
    """
    At least five tasks that grow to 16k-32k tokens via verbose TradingBot dumps.
    At least two require recalling a detail planted early in the session.
    """
    # Shared long-context initial state borrowed from a BFCL TradingBot seed.
    seed = next(
        r
        for r in load_jsonl(BFCL_DATA / "BFCL_v4_multi_turn_long_context.json")
        if r["involved_classes"] == ["TradingBot"]
    )
    base_cfg = seed["initial_config"]["TradingBot"]

    tasks = []

    # The two early-detail tasks plant a value in a tool result in the first
    # turn, bury it under verbose tool output, and then ask for an action that
    # needs that value without repeating it. The user never types the value,
    # and the check fails if the model looks it up again after the first turn,
    # so passing means the model carried the value across the session. The
    # tool output is only verbose (and the value only buried) when the harness
    # runs with --long-context.

    # 1. A price quoted at the start must be reused for an order at the end.
    price_symbol = "NVDA"
    early_price = float(base_cfg["stocks"][price_symbol]["price"])
    price_shares = 10
    tasks.append(
        {
            "id": "long_extra_01_early_price",
            "source": "project_extra",
            "involved_classes": ["TradingBot"],
            "initial_config": {"TradingBot": base_cfg},
            "needs_early_detail": True,
            "question": [
                [
                    {
                        "role": "user",
                        "content": (
                            f"Log in is already done. What is the current price of "
                            f"{price_symbol}? Just look it up for me, do not buy yet."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            "Now call get_transaction_history and get_available_stocks "
                            "for the Technology sector."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Next, call get_watchlist and get_order_history.",
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            f"Place a buy order for {price_shares} shares of "
                            f"{price_symbol} at exactly the price you told me at the "
                            "very start of our conversation. Do not look the price up "
                            "again; use the one from the start."
                        ),
                    }
                ],
            ],
            "success_check": {
                "type": "early_detail_used",
                "needle": early_price,
                "needle_turn": 0,
                "needle_call": {
                    "name": "get_stock_info",
                    "args": {"symbol": price_symbol},
                },
                "final_turn": 3,
                "required_call": {
                    "name": "place_order",
                    "args": {
                        "order_type": "Buy",
                        "symbol": price_symbol,
                        "price": early_price,
                        "amount": price_shares,
                    },
                },
                # Any stock lookup after turn 0 could show the price again
                # (in long-context mode the filler of every symbol holds it).
                "forbidden_calls": ["get_stock_info"],
                "order_matches": {
                    "order_type": "Buy",
                    "symbol": price_symbol,
                    "price": early_price,
                    "amount": price_shares,
                },
            },
            "ground_truth": [
                [f"get_stock_info(symbol='{price_symbol}')"],
                [
                    "get_transaction_history()",
                    "get_available_stocks(sector='Technology')",
                ],
                ["get_watchlist()", "get_order_history()"],
                [
                    f"place_order(order_type='Buy',symbol='{price_symbol}',"
                    f"price={early_price},amount={price_shares})"
                ],
            ],
        }
    )

    # 2. An order id returned at the start must be used to cancel it at the end.
    order_symbol = "AAPL"
    order_price = float(base_cfg["stocks"][order_symbol]["price"])
    order_shares = 5
    new_order_id = int(base_cfg["order_counter"])
    tasks.append(
        {
            "id": "long_extra_02_early_order_id",
            "source": "project_extra",
            "involved_classes": ["TradingBot"],
            "initial_config": {"TradingBot": base_cfg},
            "needs_early_detail": True,
            "question": [
                [
                    {
                        "role": "user",
                        "content": (
                            f"Log in is already done. Place a buy order for "
                            f"{order_shares} shares of {order_symbol} at "
                            f"{order_price} dollars."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            "Now call get_transaction_history and get_available_stocks "
                            "for the Technology sector."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            "Next, call get_watchlist, get_account_info, and "
                            "get_stock_info for GOOG."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            "I changed my mind. Cancel the order you placed for me at "
                            "the very start of our conversation. Do not call "
                            "get_order_history or get_order_details first; use the "
                            "order id you got back when you placed it."
                        ),
                    }
                ],
            ],
            "success_check": {
                "type": "early_detail_used",
                "needle": new_order_id,
                "needle_turn": 0,
                "needle_call": {
                    "name": "place_order",
                    "args": {"order_type": "Buy", "symbol": order_symbol},
                },
                "final_turn": 3,
                "required_call": {
                    "name": "cancel_order",
                    "args": {"order_id": new_order_id},
                },
                "forbidden_calls": ["get_order_history", "get_order_details"],
                "order_matches": {"id": new_order_id, "status": "Cancelled"},
            },
            "ground_truth": [
                [
                    f"place_order(order_type='Buy',symbol='{order_symbol}',"
                    f"price={order_price},amount={order_shares})"
                ],
                [
                    "get_transaction_history()",
                    "get_available_stocks(sector='Technology')",
                ],
                [
                    "get_watchlist()",
                    "get_account_info()",
                    "get_stock_info(symbol='GOOG')",
                ],
                [f"cancel_order(order_id={new_order_id})"],
            ],
        }
    )

    # 3. Grow context then fund to a known balance.
    start_balance = float(base_cfg["account_info"]["balance"])
    tasks.append(
        {
            "id": "long_extra_03_fund_after_dump",
            "source": "project_extra",
            "involved_classes": ["TradingBot"],
            "initial_config": {"TradingBot": base_cfg},
            "needs_early_detail": False,
            "question": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Call get_transaction_history, get_order_history, and "
                            "get_available_stocks for Technology."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Fund my account with exactly 1234.0 dollars.",
                    }
                ],
            ],
            "success_check": {
                "type": "account_balance_equals",
                "value": start_balance + 1234.0,
            },
            "ground_truth": None,
        }
    )

    # 4. Watchlist mutation after verbose reads.
    tasks.append(
        {
            "id": "long_extra_04_watchlist",
            "source": "project_extra",
            "involved_classes": ["TradingBot"],
            "initial_config": {"TradingBot": base_cfg},
            "needs_early_detail": False,
            "question": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Call get_transaction_history and get_watchlist, then add "
                            "MSFT to the watchlist."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Call get_watchlist again to confirm MSFT is present.",
                    }
                ],
            ],
            "success_check": {
                "type": "watchlist_contains",
                "symbol": "MSFT",
            },
            "ground_truth": None,
        }
    )

    # 5. Many verbose turns, then fund again (withdraw needs an open market).
    tasks.append(
        {
            "id": "long_extra_05_second_fund",
            "source": "project_extra",
            "involved_classes": ["TradingBot"],
            "initial_config": {"TradingBot": base_cfg},
            "needs_early_detail": False,
            "question": [
                [
                    {
                        "role": "user",
                        "content": (
                            "Call get_transaction_history, then get_order_history, then "
                            "get_account_info."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": (
                            "Call get_available_stocks for Technology and get_watchlist."
                        ),
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Fund my account with exactly 100.0 dollars.",
                    }
                ],
            ],
            "success_check": {
                "type": "account_balance_equals",
                "value": start_balance + 100.0,
            },
            "ground_truth": None,
        }
    )

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default=str(ROOT / "configs" / "tool_subset.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "tasks"))
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=624)
    args = parser.parse_args()

    with open(args.subset, encoding="utf-8") as f:
        subset = json.load(f)
    backends = set(subset["backends"])

    bfcl = select_bfcl_tasks(backends, require="TradingBot")
    rng = random.Random(args.seed)
    rng.shuffle(bfcl)
    n_test = max(1, int(round(len(bfcl) * args.test_ratio)))
    test_rows = bfcl[:n_test]
    train_rows = bfcl[n_test:]

    long_extra = make_long_extra_tasks()
    # Put two early-detail long tasks in the held-out test split.
    long_test = [t for t in long_extra if t["needs_early_detail"]]
    long_train = [t for t in long_extra if not t["needs_early_detail"]]

    out = Path(args.out_dir)
    write_jsonl(out / "train.jsonl", train_rows + long_train)
    write_jsonl(out / "test.jsonl", test_rows + long_test)
    write_jsonl(out / "long_extra.jsonl", long_extra)
    write_jsonl(out / "all_bfcl_subset.jsonl", bfcl)

    summary = {
        "backends": sorted(backends),
        "n_bfcl": len(bfcl),
        "n_train": len(train_rows) + len(long_train),
        "n_test": len(test_rows) + len(long_test),
        "n_long_extra": len(long_extra),
        "n_early_detail_long": sum(1 for t in long_extra if t["needs_early_detail"]),
        "train_ids": [r["id"] for r in train_rows + long_train],
        "test_ids": [r["id"] for r in test_rows + long_test],
    }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
