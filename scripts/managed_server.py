"""Own one local llama-server process for a demo or measurement."""

import os
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from run_harness import ROOT


def buffer_sizes(log: Path) -> dict[str, float]:
    sizes = {}
    pattern = r"\b(model|KV|compute|output) buffer size\s*=\s*([\d.]+) MiB"
    for field, size in re.findall(pattern, log.read_text(encoding="utf-8", errors="replace")):
        sizes[field] = sizes.get(field, 0.0) + float(size)
    return sizes


@contextmanager
def local_server(config: Path, cfg: dict, client, log: Path, *, cores=None):
    server = cfg["server"]
    if not (ROOT / ".venv/bin/python").is_file():
        raise RuntimeError("Run setup.sh first so start_server.sh can load the selected YAML")
    if not (ROOT / cfg["gguf"]).is_file():
        raise FileNotFoundError(cfg["gguf"])
    # A second process on the same port would invalidate the stack comparison.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((server["host"], server["port"]))
    env = os.environ.copy()
    for key in ("MODEL", "HOST", "PORT", "CTX", "CTX_MAX", "THREADS", "THREADS_BATCH",
                "PARALLEL", "A1_CPU_LIST", "SERVER_TIMEOUT"):
        env.pop(key, None)
    env["A1_CONFIG"] = str(config.resolve())
    if cores:
        env["A1_CPU_LIST"] = cores
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        started = time.perf_counter()
        process = subprocess.Popen(
            ["bash", "scripts/start_server.sh"], cwd=ROOT, env=env,
            stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            while not client.health():
                if process.poll() is not None or time.perf_counter() - started > 300:
                    raise RuntimeError(f"Server did not start. See {log}")
                time.sleep(0.2)
            if process.poll() is not None:
                raise RuntimeError(f"Server exited. See {log}")
            yield (time.perf_counter() - started) * 1000
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
