#!/usr/bin/env python3
"""Serialize BFCL training trajectories, including the tools and their real replies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/gorilla/berkeley-function-call-leaderboard"))

from a1_agent.backends import ToolRuntime
from a1_agent.context import OutputPolicy
from a1_agent.reference import replay_turn
from a1_agent.schemas import load_bfcl_tool_docs, schemas_system_prompt


def training_traces():
    directory = ROOT / "data/tasks"
    held_out = {json.loads(line)["id"] for line in
                (directory / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    subset = json.loads((ROOT / "configs/tool_subset.json").read_text(encoding="utf-8"))
    docs = load_bfcl_tool_docs(subset["backends"])
    schemas = {doc["name"]: doc for doc in docs}
    system = schemas_system_prompt(docs)
    with (directory / "train.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(line)
            if task["id"] in held_out:
                raise ValueError(f"Train/test overlap: {task['id']}")
            if not task.get("ground_truth"):
                continue
            runtime = ToolRuntime(task["initial_config"], task["involved_classes"],
                                  test_entry_id=task["id"], long_context=True)
            messages = [{"role": "system", "content": system}]
            try:
                for index in range(len(task["question"])):
                    messages.extend(replay_turn(runtime, task, index, schemas, OutputPolicy("full")))
            finally:
                runtime.close()
            yield messages


def render(messages: list[dict]) -> str:
    lines = []
    for message in messages:
        body = message.get("content") or ""
        for call in message.get("tool_calls", []):
            fn = call["function"]
            data = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
            body += "<tool_call>\n" + json.dumps(data, ensure_ascii=False) + "\n</tool_call>"
        lines.append(f"<|im_start|>{message['role']}\n{body}<|im_end|>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(ROOT / "models" / "calibration" / "tool_chat_corpus.txt"),
    )
    parser.add_argument(
        "--splits",
        default="train", choices=["train"], help="Calibration is restricted to training data",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks = [render(trace) for trace in training_traces()]
    if not chunks:
        raise SystemExit("No calibration text extracted")
    text = "\n\n".join(chunks)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(chunks)} training trajectories, {len(text)} chars)")


if __name__ == "__main__":
    main()
