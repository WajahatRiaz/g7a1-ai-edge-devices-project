"""Score Qwen3 decoder blocks on train traces and export a smaller HF checkpoint."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def block_importance(backbone, tokens, samples, length):
    """Average 1 - cosine(input, output) before the model's final normalization."""
    if tokens.numel() < length:
        raise ValueError("Calibration corpus is shorter than one window")
    layers = backbone.layers
    totals = torch.zeros(len(layers), dtype=torch.float64, device=tokens.device)

    def measure(index):
        def hook(module, inputs, kwargs, output):
            before = inputs[0] if inputs else kwargs["hidden_states"]
            after = output[0] if isinstance(output, tuple) else output
            similarity = F.cosine_similarity(before.float(), after.float(), dim=-1)
            totals[index] += (1 - similarity).mean()
        return hook

    hooks = [layer.register_forward_hook(measure(i), with_kwargs=True)
             for i, layer in enumerate(layers)]
    try:
        starts = torch.linspace(0, tokens.numel() - length, steps=samples).long()
        for start in starts.tolist():
            backbone(input_ids=tokens[start:start + length].unsqueeze(0), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return (totals / samples).tolist()


def recover(model, tokenizer, text, length):
    """One optional LoRA pass with loss only on training tool calls."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    adapter = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    ))
    adapter.train()
    trainable = [param for param in adapter.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    losses = []
    for trace in text.split("<|im_start|>system\n")[1:]:
        for match in re.finditer(r"<tool_call>.*?</tool_call><\|im_end\|>", trace, re.DOTALL):
            target = tokenizer.encode(match.group(), add_special_tokens=False)
            if len(target) >= length:
                continue
            prefix = tokenizer.encode(trace[:match.start()], add_special_tokens=False)
            prefix = prefix[-(length - len(target)):]
            ids = torch.tensor([prefix + target], device=model.device)
            labels = ids.clone()
            labels[:, :len(prefix)] = -100
            optimizer.zero_grad(set_to_none=True)
            loss = adapter(input_ids=ids, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite recovery loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(loss.item())
    if not losses:
        raise ValueError("No complete training calls fit the recovery window")
    return adapter.merge_and_unload().eval(), losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/hf/Qwen3-1.7B"))
    parser.add_argument("--drop", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--recover", action="store_true", help="Merge a tool-call LoRA (requires peft)")
    args = parser.parse_args()
    if min(args.samples, args.length) < 1:
        parser.error("samples and length must be positive")
    corpus = Path("models/calibration/tool_chat_corpus.txt")
    suffix = "-recovered" if args.recover else ""
    out = Path(f"models/hf/Qwen3-1.7B-drop{args.drop}{suffix}")
    if out.exists():
        parser.error(f"Choose a fresh destination or archive the existing checkpoint at {out}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype="auto",
    ).eval().to(args.device)
    if model.config.model_type != "qwen3":
        parser.error("This experiment supports Qwen3 decoder blocks only")
    text = corpus.read_text(encoding="utf-8")
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(args.device)
    scores = block_importance(model.model, tokens, args.samples, args.length)
    if not torch.isfinite(torch.tensor(scores)).all():
        raise ValueError("Non-finite importance score")
    removed = sorted(range(len(scores)), key=scores.__getitem__)[:args.drop]
    kept = [i for i in range(len(scores)) if i not in removed]
    model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in kept])
    for index, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = index
    model.config.num_hidden_layers = len(kept)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [model.config.layer_types[i] for i in kept]
    losses = []
    if args.recover:
        model, losses = recover(model, tokenizer, text, args.length)
    # Publish only complete checkpoints. The source model stays available for controls.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        model.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        (stage / "importance.json").write_text(json.dumps({
            "source": str(args.model), "corpus": str(corpus), "samples": args.samples,
            "length": args.length, "scores": scores, "removed": removed, "kept": kept,
            "corpus_sha256": hashlib.sha256(text.encode()).hexdigest(), "recovery_losses": losses,
        }, indent=2), encoding="utf-8")
        stage.rename(out)
    print(f"Removed blocks {removed}. Wrote {out}")


if __name__ == "__main__":
    main()
