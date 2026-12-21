"""Replay known BFCL turns for training traces and isolated-turn evaluation."""

import json

from a1_agent.backends import ToolRuntime
from a1_agent.context import OutputPolicy
from a1_agent.scoring import parse_call_string


def replay_turn(runtime: ToolRuntime, task: dict, index: int, schemas: dict,
                policy: OutputPolicy) -> list[dict]:
    messages = list(task["question"][index])
    for step, raw in enumerate(task["ground_truth"][index]):
        name, args = parse_call_string(raw)
        properties = schemas[name]["parameters"].get("properties", {})
        # Some BFCL answers use a positional argument, e.g. the sector.
        for position, key in enumerate(properties):
            positional = f"_pos{position}"
            if positional in args:
                args[key] = args.pop(positional)
        result, = runtime.execute([{"name": name, "arguments": args}])
        call_id = f"ref_{index}_{step}"
        messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{
                "type": "function", "id": call_id,
                "function": {"name": name, "arguments": json.dumps(args)},
            }],
        })
        messages.append({
            "role": "tool", "tool_call_id": call_id,
            "content": policy.render(name, result),
        })
    return messages
