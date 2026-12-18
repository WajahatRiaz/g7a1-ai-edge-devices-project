#!/usr/bin/env python3
"""Task 4c: verify chat-template prefix stability and prompt-cache reuse (llama-server)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]


def apply_prompt(base_url: str, messages: list, timeout: float) -> str:
    r = requests.post(
        f"{base_url}/apply-template",
        json={"messages": messages},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["prompt"]


def chat_turn(
    base_url: str,
    messages: list,
    *,
    cache_prompt: bool,
    max_tokens: int,
    timeout: float,
    tools: list | None = None,
) -> dict:
    body: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "cache_prompt": cache_prompt,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tools is not None:
        body["tools"] = tools
    r = requests.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments" / "q8_prompt_cache.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    client = cfg["client"]
    host, port = cfg["server"]["host"], cfg["server"]["port"]
    base_url = (args.base_url or f"http://{host}:{port}").rstrip("/")
    timeout = float(client.get("timeout_s", 3600))

    requests.get(f"{base_url}/health", timeout=10).raise_for_status()

    system = (
        "You are a tool-calling agent. Reply briefly."
        if not client.get("schemas_in_system_prompt")
        else "You are a tool-calling agent with TradingBot tools. Reply briefly."
    )
    messages: list[dict] = [{"role": "system", "content": system}]
    prompts: list[str] = []
    renders: list[dict] = []

    steps = [
        {"role": "user", "content": "What is my account balance?"},
        {
            "role": "assistant",
            "content": '<tool_call>{"name":"get_account_info","arguments":{}}</tool_call>',
        },
        {
            "role": "tool",
            "content": '{"balance": 10000, "currency": "USD"}',
        },
        {"role": "user", "content": "Add AAPL to my watchlist."},
    ]

    for step in steps:
        messages.append(step)
        prompt = apply_prompt(base_url, messages, timeout)
        prompts.append(prompt)
        renders.append(
            {
                "n_messages": len(messages),
                "prompt_chars": len(prompt),
                "prompt_sha256_16": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            }
        )

    prefix_checks: list[dict] = []
    for i in range(1, len(prompts)):
        prev_prompt, prompt = prompts[i - 1], prompts[i]
        prefix_checks.append(
            {
                "turn_index": i,
                "prefix_bytes_match": prompt.startswith(prev_prompt),
                "prev_len": len(prev_prompt),
                "curr_len": len(prompt),
            }
        )

    chats: list[dict] = []

    # One live completion per stage with cache on (after first user message).
    probe_messages = [messages[0], messages[1]]
    first = chat_turn(
        base_url, probe_messages, cache_prompt=True, max_tokens=32, timeout=timeout
    )
    chats.append({"stage": "after_turn_1_user", "timings": first.get("timings"), "usage": first.get("usage")})

    full_through_tool = messages[:3]
    second = chat_turn(
        base_url, full_through_tool, cache_prompt=True, max_tokens=32, timeout=timeout
    )
    chats.append({"stage": "after_tool_result", "timings": second.get("timings"), "usage": second.get("usage")})

    report = {
        "config": args.config,
        "cache_prompt": True,
        "renders": renders,
        "prefix_checks": prefix_checks,
        "all_prefixes_stable": all(p["prefix_bytes_match"] for p in prefix_checks),
        "chat_probes": chats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}")
    if prefix_checks and not report["all_prefixes_stable"]:
        sys.exit(1)


if __name__ == "__main__":
    main()