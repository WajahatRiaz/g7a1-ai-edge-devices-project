"""LoRA fine-tuning of the full model on its own correct, unaided turns.

Data: the attempts collect_finetune.py kept. Each is right by BFCL's rules and was made without the
checker, so the model learns to do without help.
Loss covers only what the model writes in that turn. Train and test tasks are never used.

Every sample starts with the same system prompt and tool list (about 6,800 tokens). It is run
once per step without gradients, which keeps the memory and time low.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
START, END = "<|im_start|>assistant\n", "<|im_end|>"


def conversation(messages):
    """The logged messages as the chat template expects them."""
    out = []
    for message in messages:
        message = dict(message, content=message.get("content") or "")
        if message.get("tool_calls"):
            calls = [c["function"] for c in message["tool_calls"]]
            message["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": (
                json.loads(c["arguments"] or "{}") if isinstance(c["arguments"], str) else c["arguments"])}} for c in calls]
        out.append(message)
    return out


def encode(tokenizer, text, question):
    """Token ids and a mask that is true only for what the model wrote after the question."""
    spans, at = [], text.rindex(f"<|im_start|>user\n{question}")
    while (at := text.find(START, at)) >= 0:
        at += len(START)
        stop = text.index(END, at) + len(END)
        spans.append((at, stop))
        at = stop
    coded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    mask = [any(a >= lo and b <= hi for lo, hi in spans) for a, b in coded["offset_mapping"]]
    return coded["input_ids"], mask


def load_samples(folder, tokenizer, tools):
    samples = []
    for path in sorted(folder.glob("finetune_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if not row["messages"]:
            continue
        messages = conversation(row["messages"])
        question = [m["content"] for m in messages if m["role"] == "user"][-1]
        ids, mask = encode(tokenizer, tokenizer.apply_chat_template(messages, tools=tools, tokenize=False), question)
        samples.append({"task": row["task_id"], "kind": row["kind"], "ids": ids, "mask": mask})
    return samples


def weights(folder, samples, cap=8.0):
    """Give every kind of request the share it has in the tasks, and more if the model often fails it."""
    report = {}
    for path in folder.glob("finetune_*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        seen = report.setdefault(row["kind"], [0, 0, 0])
        seen[0] += 1
        seen[1] += bool(row["messages"]) and row["attempts"] == 1
        seen[2] += bool(row["messages"])
    share = {k: (n / max(kept, 1)) * (1.25 - first / n) for k, (n, first, kept) in report.items()}
    low = min(share.values())
    return [min(cap, share[s["kind"]] / low) for s in samples]


def shared_prefix(samples):
    first, size = samples[0]["ids"], min(len(s["ids"]) for s in samples)
    for s in samples:
        size = next((i for i in range(size) if s["ids"][i] != first[i]), size)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/hf/Qwen3-1.7B")
    parser.add_argument("--sessions", type=Path, default=ROOT / "results/finetune/turns")
    parser.add_argument("--out", type=Path, default=ROOT / "models/hf/Qwen3-1.7B-tools")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-suffix", type=int, default=3500, help="Skip longer samples after the shared prefix")
    parser.add_argument("--steps", type=int, help="Stop early, for a smoke test (nothing is saved)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; archive it first")
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    random.seed(1)
    tools = json.loads((args.sessions / "tools.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    samples = load_samples(args.sessions, tokenizer, tools)
    prefix = shared_prefix(samples)
    total = len(samples)
    samples = [s for s in samples if len(s["ids"]) - prefix <= args.max_suffix]
    names = sorted({s["task"] for s in samples})
    held = set(random.sample(names, max(1, len(names) // 20)))
    valid, train = [s for s in samples if s["task"] in held], [s for s in samples if s["task"] not in held]
    print(f"{total} clean turns, {len(samples)} short enough; train {len(train)}, validation {len(valid)}; "
          f"shared prefix {prefix}, mean rest {sum(len(s['ids']) for s in samples) / len(samples) - prefix:.0f}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.steps or math.ceil(len(train) * args.epochs / args.batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps))))
    base = model.get_base_model()
    head = torch.tensor([samples[0]["ids"][:prefix]], device="cuda")

    def prefix_cache():
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            cache = base.model(input_ids=head, use_cache=True).past_key_values
        return cache.to_legacy_cache()

    def loss_for(sample, cached):
        ids = torch.tensor([sample["ids"][prefix:]], device="cuda")
        wanted = torch.tensor(sample["mask"][prefix + 1:], device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            hidden = base.model(input_ids=ids, past_key_values=DynamicCache.from_legacy_cache(cached), use_cache=True).last_hidden_state
            logits = base.lm_head(hidden[0, :-1][wanted])
        return F.cross_entropy(logits.float(), ids[0, 1:][wanted])

    @torch.no_grad()
    def validate():
        model.eval()
        cached = prefix_cache()
        value = sum(loss_for(s, cached).item() for s in valid) / len(valid)
        model.train()
        return value

    chance = weights(args.sessions, train)
    log = {"validation": [[0, validate()]], "train": []}
    print("validation loss before", log["validation"][0][1], flush=True)
    started = time.time()
    for step in range(1, steps + 1):
        batch = random.choices(train, chance, k=args.batch)
        cached = prefix_cache()
        losses = []
        for sample in batch:
            loss = loss_for(sample, cached)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            (loss / len(batch)).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        log["train"].append(sum(losses) / len(losses))
        if step % 10 == 0 or step == steps:
            left = (time.time() - started) / step * (steps - step)
            print(f"step {step}/{steps} loss {sum(log['train'][-10:]) / len(log['train'][-10:]):.4f} "
                  f"left {left / 60:.1f} min peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if step % max(1, steps // 4) == 0:
            log["validation"].append([step, validate()])
            print("validation loss", log["validation"][-1], flush=True)
    if args.steps:
        return
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    log.update(samples=len(samples), train_samples=len(train), steps=steps, epochs=args.epochs, batch=args.batch, lr=args.lr,
               rank=args.rank, seconds=time.time() - started)
    (args.out / "finetune.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
