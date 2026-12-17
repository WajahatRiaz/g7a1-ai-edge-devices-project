"""Interactive TradingBot and MessageAPI demo with latency by component."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import yaml

from managed_server import local_server
from run_harness import ROOT, make_harness


def demo_task(questions):
    return {
        "id": "interactive_demo",
        "question": questions,
        "involved_classes": ["TradingBot", "MessageAPI"],
        "initial_config": {
            "TradingBot": {"authenticated": True, "market_status": "Open", "order_counter": 15000},
            "MessageAPI": {"current_user": "USR001"},
        },
    }


def ask():
    while True:
        try:
            prompt = input("You > ").strip()
        except EOFError:
            return None
        if prompt in ("/quit", "/exit"):
            return None
        if prompt:
            return prompt


def conversation(first):
    prompt = first
    while prompt:
        yield [{"role": "user", "content": prompt}]
        prompt = ask()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/q8_prompt_cache.yaml")
    parser.add_argument("--attach", action="store_true", help="Use an already running server")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cores", help="CPU list for taskset on Linux")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    harness = make_harness(cfg, seed=args.seed)
    print("Simulated trading account and Alice's inbox. Type /quit to finish.")
    first = ask()  # Exclude time spent typing from cold start.
    if not first:
        return
    if args.attach and not harness.client.health():
        parser.error("Start the configured server first or omit --attach")
    server = nullcontext(None) if args.attach else local_server(
        args.config, cfg, harness.client, ROOT / "results/demo/server.log", cores=args.cores
    )
    with server as startup_ms:
        if startup_ms is not None:
            print(f"Server ready in {startup_ms / 1000:.2f} s")
        first_call = True
        requests = 0
        totals = [0.0, 0.0, 0.0]

        def show(step, message):
            nonlocal first_call, requests
            requests += 1
            if step.tool_calls and first_call:
                first_call = False
                if step.turn_index == 0:
                    elapsed = (startup_ms or 0) + step.elapsed_ms
                    mode = "Warm" if args.attach else "Cold"
                    print(f"{mode} time to first call {elapsed / 1000:.2f} s")
            for call, validity in zip(step.tool_calls, step.call_validity):
                print(f"Tool > {call['name']} {json.dumps(call['arguments'])}  valid={validity['ok']}")
            totals[0] += step.prefill_ms or 0
            totals[1] += step.decode_ms or 0
            totals[2] += step.tool_ms or 0
            if not step.tool_calls:
                print("Agent >", message.get("content") or "(empty reply)")
            elif requests == harness.max_tool_iters:
                print("Tool iteration limit reached for this turn.")
            if not step.tool_calls or requests == harness.max_tool_iters:
                print(f"Prefill {totals[0]:.0f} ms   Decode {totals[1]:.0f} ms   Tools {totals[2]:.0f} ms")
                requests = 0
                totals[:] = [0.0, 0.0, 0.0]

        result = harness.run_task(demo_task(conversation(first)), on_step=show)
        if result.error:
            raise SystemExit(result.error)


if __name__ == "__main__":
    main()
