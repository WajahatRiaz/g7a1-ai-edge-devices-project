#!/usr/bin/env python3
"""Simplified roofline labels per dashboard run (memory- vs compute-bound).

Uses characterization sweep at the longest prompt length when present;
otherwise medians from harness turn timings. Assumptions are documented in
configs/roofline.yaml — not a cycle-accurate llama.cpp model.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs" / "roofline.yaml"


def load_constants(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_CFG
    with open(cfg_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _gib_to_bytes(gib: float) -> float:
    return gib * (1024**3)


def weight_bytes_for_stack(stack: dict[str, Any], constants: dict[str, Any]) -> float:
    weights = (stack or {}).get("weights") or "unknown"
    weight_gib = (constants.get("weight_gib") or {}).get(weights)
    if weight_gib is None:
        weight_gib = (constants.get("weight_gib") or {}).get("unknown", 3.8)
    return _gib_to_bytes(float(weight_gib))


def kv_scale_for_stack(stack: dict[str, Any], constants: dict[str, Any]) -> float:
    factors = constants.get("kv_quant_factor") or {}
    ctype = (stack or {}).get("cache_type_k") or (stack or {}).get("cache_type_v")
    if ctype:
        return float(factors.get(str(ctype), factors.get("default", 1.0)))
    return float(factors.get("default", 1.0))


def median(values: list[float]) -> float | None:
    nums = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not nums:
        return None
    nums.sort()
    mid = len(nums) // 2
    if len(nums) % 2:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2


def turns_of(run: dict[str, Any]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for session in run.get("sessions") or []:
        turns.extend(session.get("turns") or [])
    return turns


def harness_throughput(run: dict[str, Any]) -> tuple[float | None, float | None, int | None]:
    decode_rates: list[float] = []
    prefill_rates: list[float] = []
    prompt_tokens: list[int] = []
    for turn in turns_of(run):
        prefill_ms = turn.get("prefill_ms")
        decode_ms = turn.get("decode_ms")
        prompt_tok = turn.get("prompt_tokens")
        completion_tok = turn.get("completion_tokens")
        if prompt_tok is not None:
            prompt_tokens.append(int(prompt_tok))
        evaluated = turn.get("tokens_reprocessed")
        if evaluated is None:
            evaluated = prompt_tok
        if prefill_ms and evaluated:
            prefill_rates.append(float(evaluated) / (float(prefill_ms) / 1000.0))
        if decode_ms and completion_tok:
            decode_rates.append(float(completion_tok) / (float(decode_ms) / 1000.0))
    return median(prefill_rates), median(decode_rates), max(prompt_tokens) if prompt_tokens else None


def longest_sweep_row(run: dict[str, Any]) -> dict[str, Any] | None:
    measurements = (run.get("characterization") or {}).get("measurements") or []
    if not measurements:
        return None
    return max(measurements, key=lambda row: row.get("requested_tokens_approx") or 0)


def _phase_roofline(
    *,
    tok_s: float | None,
    context_tokens: int,
    weight_bytes: float,
    kv_bytes_per_token: float,
    kv_scale: float,
    model_params: float,
    peak_bandwidth_gbps: float,
    peak_compute_gflops: float,
    prefill: bool,
    microbatch: int = 512,
) -> dict[str, Any] | None:
    if tok_s is None or tok_s <= 0 or context_tokens <= 0:
        return None

    if prefill:
        # Approximate one weight read per microbatch plus each token's KV write.
        passes = math.ceil(context_tokens / microbatch)
        bytes_per_token = weight_bytes * passes / context_tokens + kv_bytes_per_token * kv_scale
        flops_per_token = 2.0 * model_params
    else:
        # Autoregressive decode: read weights + full KV prefix each step.
        kv_bytes = kv_bytes_per_token * kv_scale * context_tokens
        bytes_per_token = weight_bytes + kv_bytes
        flops_per_token = 2.0 * model_params

    achieved_gbps = bytes_per_token * tok_s / 1e9
    modeled_gflops = flops_per_token * tok_s / 1e9
    arithmetic_intensity = flops_per_token / bytes_per_token if bytes_per_token else None

    ridge_ai = peak_compute_gflops / peak_bandwidth_gbps
    envelope_gflops = None
    if arithmetic_intensity is not None:
        envelope_gflops = min(
            peak_compute_gflops,
            peak_bandwidth_gbps * arithmetic_intensity,
        )
    achieved_gflops = modeled_gflops

    util_compute = modeled_gflops / peak_compute_gflops if peak_compute_gflops else None
    util_memory = achieved_gbps / peak_bandwidth_gbps if peak_bandwidth_gbps else None

    # Below the ridge point on the roofline → memory-bound region.
    binding = "memory"
    if arithmetic_intensity is not None and ridge_ai and arithmetic_intensity >= ridge_ai:
        binding = "compute"
    if util_compute is not None and util_memory is not None:
        if util_compute > util_memory * 1.05:
            binding = "compute"
        elif util_memory > util_compute * 1.05:
            binding = "memory"
        else:
            binding = "balanced"

    return {
        "tok_s": tok_s,
        "context_tokens": context_tokens,
        "bytes_per_token": round(bytes_per_token),
        "arithmetic_intensity": round(arithmetic_intensity, 3) if arithmetic_intensity else None,
        "achieved_gbps": round(achieved_gbps, 2),
        "modeled_gflops": round(modeled_gflops, 2),
        "roof_envelope_gflops": round(envelope_gflops, 2) if envelope_gflops is not None else None,
        "achieved_gflops": round(achieved_gflops, 2),
        "utilization_vs_roof": {
            "memory": round(util_memory, 3) if util_memory is not None else None,
            "compute": round(util_compute, 3) if util_compute is not None else None,
        },
        "binding": binding,
    }


def analyze_run(run: dict[str, Any], constants: dict[str, Any] | None = None) -> dict[str, Any] | None:
    constants = constants or load_constants()
    stack = run.get("stack") or {}
    model_params = float(constants.get("model_params") or 1.7e9)
    kv_bytes_per_token = float(constants.get("kv_bytes_per_token") or 114688)
    peak_bandwidth_gbps = float(constants.get("peak_bandwidth_gbps") or 12.8)
    peak_compute_gflops = float(constants.get("peak_compute_gflops") or 40.0)
    weight_bytes = weight_bytes_for_stack(stack, constants)
    kv_scale = kv_scale_for_stack(stack, constants)

    sweep_row = longest_sweep_row(run)
    harness_prefill, harness_decode, harness_ctx = harness_throughput(run)

    if sweep_row:
        context_tokens = int(sweep_row.get("prompt_n") or sweep_row.get("requested_tokens_approx") or 0)
        prefill_tok_s = sweep_row.get("prompt_per_second")
        decode_tok_s = sweep_row.get("predicted_per_second")
        source = "characterization_sweep"
        anchor = sweep_row.get("requested_tokens_approx")
    else:
        context_tokens = int(harness_ctx or stack.get("context_size") or 4096)
        prefill_tok_s = harness_prefill
        decode_tok_s = harness_decode
        source = "harness_turns"
        anchor = context_tokens

    prefill = _phase_roofline(
        tok_s=float(prefill_tok_s) if prefill_tok_s is not None else None,
        context_tokens=context_tokens,
        weight_bytes=weight_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_scale=kv_scale,
        model_params=model_params,
        peak_bandwidth_gbps=peak_bandwidth_gbps,
        peak_compute_gflops=peak_compute_gflops,
        prefill=True,
        microbatch=int(constants.get("prefill_microbatch", 512)),
    )
    decode = _phase_roofline(
        tok_s=float(decode_tok_s) if decode_tok_s is not None else None,
        context_tokens=context_tokens,
        weight_bytes=weight_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_scale=kv_scale,
        model_params=model_params,
        peak_bandwidth_gbps=peak_bandwidth_gbps,
        peak_compute_gflops=peak_compute_gflops,
        prefill=False,
    )
    if not prefill and not decode:
        return None

    return {
        "model": "simplified_roofline_v2",
        "source": source,
        "anchor_context_tokens": anchor,
        "assumptions": {
            "peak_bandwidth_gbps": peak_bandwidth_gbps,
            "peak_compute_gflops": peak_compute_gflops,
            "prefill_microbatch": constants.get("prefill_microbatch", 512),
            "model_params": model_params,
            "weight_bytes": round(weight_bytes),
            "kv_bytes_per_token": kv_bytes_per_token,
            "kv_scale": kv_scale,
            "flops_per_token": int(2 * model_params),
        },
        "prefill": prefill,
        "decode": decode,
    }


if __name__ == "__main__":
    import json
    import sys

    data = json.load(sys.stdin)
    const = load_constants()
    for run in data.get("runs") or []:
        label = run.get("id")
        roof = analyze_run(run, const)
        if roof:
            p = roof.get("prefill") or {}
            d = roof.get("decode") or {}
            print(
                f"{label}: prefill={p.get('binding')} decode={d.get('binding')} "
                f"({roof.get('source')})"
            )
