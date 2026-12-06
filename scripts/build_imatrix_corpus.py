#!/usr/bin/env python3
"""Build a calibration text file for llama-imatrix from task JSONL user turns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract_user_text(task: dict) -> list[str]:
    lines: list[str] = []
    for turn_group in task.get("question") or []:
        if not isinstance(turn_group, list):
            continue
        for msg in turn_group:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = (msg.get("content") or "").strip()
                if content:
                    lines.append(content)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(ROOT / "models" / "calibration" / "tool_chat_corpus.txt"),
    )
    parser.add_argument(
        "--splits",
        default="train,test,long_extra",
        help="Comma-separated task splits under data/tasks/",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[str] = []
    for split in args.splits.split(","):
        split = split.strip()
        path = ROOT / "data" / "tasks" / f"{split}.jsonl"
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                task = json.loads(line)
                chunks.extend(extract_user_text(task))
    if not chunks:
        raise SystemExit("No calibration text extracted")
    text = "\n\n".join(chunks)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(chunks)} user turns, {len(text)} chars)")


if __name__ == "__main__":
    main()