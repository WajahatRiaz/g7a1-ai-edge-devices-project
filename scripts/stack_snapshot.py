#!/usr/bin/env python3
"""Build a per-run stack record for the dashboard (milestone week + model settings)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "baseline.yaml"

WEEK2_START = "2026-12-06T00:00:00+00:00"  # course Week 2 presentation


def config_path_from_command(command: list[str], root: Path = ROOT) -> Path:
    for index, part in enumerate(command):
        if part == "--config" and index + 1 < len(command):
            raw = command[index + 1]
            path = Path(raw)
            if not path.is_absolute():
                path = root / path
            return path
    return DEFAULT_CONFIG


def weight_label_from_gguf(gguf: str) -> str:
    name = Path(gguf).name.lower()
    if "bf16" in name:
        return "BF16"
    if "f16" in name or "fp16" in name:
        return "FP16"
    if re.search(r"q8[_-]?0", name):
        return "Q8_0"
    if re.search(r"q4[_-]?k[_-]?m", name):
        return "Q4_K_M"
    if re.search(r"q4[_-]?[0-9]", name):
        return "Q4"
    if re.search(r"q5[_-]?[0-9]", name):
        return "Q5"
    if re.search(r"q6[_-]?[0-9]", name):
        return "Q6"
    stem = Path(gguf).stem.upper()
    for token in ("BF16", "FP16", "Q8_0", "Q4_K", "Q5_K", "Q6_K"):
        if token.replace("_", "") in stem.replace("-", "").replace("_", ""):
            return token.replace("_K", "_K") if "Q" in token else token
    return "unknown"


def milestone_week_from_cfg(cfg: dict) -> int:
    dash = cfg.get("dashboard") or {}
    if dash.get("milestone_week") is not None:
        return int(dash["milestone_week"])
    if cfg.get("milestone_week") is not None:
        return int(cfg["milestone_week"])
    return 1


def snapshot_stack(config_path: Path | None = None, root: Path = ROOT) -> dict:
    path = config_path or DEFAULT_CONFIG
    if not path.is_file():
        return legacy_week1_stack()
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    server = cfg.get("server") or {}
    client = cfg.get("client") or {}
    gguf = str(cfg.get("gguf") or "")
    family = cfg.get("model_family") or "Qwen3"
    size = cfg.get("model_size") or "1.7B"
    weights = weight_label_from_gguf(gguf)
    kv_k = server.get("cache_type_k")
    kv_v = server.get("cache_type_v")
    stack = {
        "milestone_week": milestone_week_from_cfg(cfg),
        "config_name": cfg.get("name"),
        "config_path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "improvement": cfg.get("improvement"),
        "parent_baseline": cfg.get("parent_baseline"),
        "model": f"{family}-{size}",
        "model_family": family,
        "model_size": size,
        "weights": weights,
        "gguf": Path(gguf).name if gguf else None,
        "context_size": cfg.get("context_size"),
        "threads": server.get("threads"),
        "cache_prompt": client.get("cache_prompt"),
        "enable_thinking": client.get("enable_thinking"),
        "schemas_in_system_prompt": client.get("schemas_in_system_prompt"),
    }
    if kv_k or kv_v:
        stack["cache_type_k"] = kv_k
        stack["cache_type_v"] = kv_v
    return stack


def legacy_week1_stack() -> dict:
    return {
        "milestone_week": 1,
        "config_name": "baseline_bf16_stateless",
        "config_path": "configs/baseline.yaml",
        "model": "Qwen3-1.7B",
        "model_family": "Qwen3",
        "model_size": "1.7B",
        "weights": "BF16",
        "gguf": "qwen3-1.7b-bf16.gguf",
        "context_size": 16384,
        "threads": 4,
        "cache_prompt": False,
        "enable_thinking": True,
        "schemas_in_system_prompt": True,
    }


def infer_stack(meta: dict, command: list[str] | None, root: Path = ROOT) -> dict:
    stack = meta.get("stack")
    if isinstance(stack, dict) and stack.get("model"):
        return stack
    config_path = config_path_from_command(command or meta.get("command") or [], root)
    if config_path.is_file():
        return snapshot_stack(config_path, root)
    started = meta.get("started_at") or ""
    base = legacy_week1_stack()
    if started >= WEEK2_START:
        base = {**base, "milestone_week": 2}
    return base