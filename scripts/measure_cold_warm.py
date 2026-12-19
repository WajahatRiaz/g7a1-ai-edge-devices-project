#!/usr/bin/env python3
"""Task 8c — cold server + first completion vs warm prefix-cached completion."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from characterize_baseline import completion, make_prompt, request_timeout_s  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/experiments/q8_prompt_cache.yaml"),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    host = cfg["server"]["host"]
    port = cfg["server"]["port"]
    base_url = args.base_url or f"http://{host}:{port}"
    timeout_s = request_timeout_s(cfg)
    prompt = make_prompt(args.length)

    cold = completion(base_url, prompt, cache_prompt=False, timeout_s=timeout_s)
    warm = completion(base_url, prompt, cache_prompt=True, timeout_s=timeout_s)

    record = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "config": args.config,
        "base_url": base_url,
        "prompt_tokens_approx": args.length,
        "cold_completion": cold,
        "warm_completion": warm,
        "cold_prefill_ms": cold.get("prompt_ms"),
        "cold_decode_ms": cold.get("predicted_ms"),
        "warm_prefill_ms": warm.get("prompt_ms"),
        "warm_decode_ms": warm.get("predicted_ms"),
        "prefill_speedup": (
            (cold["prompt_ms"] / warm["prompt_ms"])
            if cold.get("prompt_ms") and warm.get("prompt_ms")
            else None
        ),
    }

    out = Path(args.out) if args.out else ROOT / "results/baseline/task8c_cold_warm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()