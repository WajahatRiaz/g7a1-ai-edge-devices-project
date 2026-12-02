#!/usr/bin/env python3
"""Print shell-friendly server settings from an A1 YAML config (for start_server.sh)."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "baseline.yaml"
    if not cfg_path.is_file():
        raise SystemExit(f"config not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    server = cfg.get("server") or {}
    gguf = Path(str(cfg.get("gguf") or "models/qwen3-1.7b-bf16.gguf"))
    if not gguf.is_absolute():
        gguf = ROOT / gguf
    ctx = int(cfg.get("context_size") or server.get("context_size") or 16384)
    ctx_max = int(cfg.get("context_size_max") or ctx)
    threads = int(server.get("threads") or 2)
    host = str(server.get("host") or "127.0.0.1")
    port = int(server.get("port") or 8080)
    ctk = server.get("cache_type_k") or ""
    ctv = server.get("cache_type_v") or ""
    parallel = int(server.get("parallel") or 1)
    name = str(cfg.get("name") or cfg_path.stem)
    print(f"export A1_CONFIG_NAME={name!r}")
    print(f"export A1_GGUF={str(gguf)!r}")
    print(f"export A1_CTX={ctx}")
    print(f"export A1_CTX_MAX={ctx_max}")
    print(f"export A1_THREADS={threads}")
    print(f"export A1_HOST={host!r}")
    print(f"export A1_PORT={port}")
    print(f"export A1_CACHE_TYPE_K={ctk!r}")
    print(f"export A1_CACHE_TYPE_V={ctv!r}")
    print(f"export A1_PARALLEL={parallel}")


if __name__ == "__main__":
    main()