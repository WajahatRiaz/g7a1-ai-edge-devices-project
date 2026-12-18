# Task 3b — memory breakdown · Task 3c — bandwidth and decode

AI624 A1 · measured on Raspberry Pi 5 (8 GB) · source: `docs/data/dashboard.json`, [Presentation.md](Presentation.md) Part 1, characterize sweeps **512 / 2048 / 4096**.

## 3b — What occupies RAM during inference

### Model weights (mmap’d GGUF)

| Format | File (repo path) | Planning size (dashboard roofline) | Measured peak server RSS (held-out 118, indicative) |
|--------|------------------|-------------------------------------|------------------------------------------------------|
| BF16 baseline | `models/qwen3-1.7b-bf16.gguf` | **3.8 GiB** | **~5.7–6.1 GiB** (weights + KV + allocator) |
| FP16 | `models/qwen3-1.7b-f16.gguf` | **3.8 GiB** | **~5.3 GiB** |
| Q8_0 | `models/qwen3-1.7b-q8_0.gguf` | **2.1 GiB** | **~5.2 GiB** (stateless) · **~4.9 GiB** (Q8 + prompt cache) |
| Q4_K_M | `models/qwen3-1.7b-q4_k_m.gguf` | **1.1 GiB** | **~3.8 GiB** |

Weight quantization reduces the mmap footprint; RSS also includes runtime buffers, KV, and jinja/chat state, so RSS ≠ file size alone.

### KV cache (grows with context)

Qwen3-1.7B on this stack: **28 layers**, 8 KV heads, 128 dim, key + value, 2 bytes/elt in BF16 KV:

\[
2 \times 28 \times 8 \times 128 \times 2 \text{ bytes} = 114{,}688 \text{ bytes/token} \approx 112 \text{ KiB/token}
\]

(`dashboard.json` → `project.roofline.kv_bytes_per_token`.)

| Context length (tokens) | KV size (BF16 K/V, approximate) |
|-------------------------|----------------------------------|
| 8,192 | **~0.9 GiB** |
| 16,384 (course baseline `-c`) | **~1.75 GiB** |
| 32,768 | **~3.5 GiB** (does not fit beside 3.8 GiB BF16 on 8 GB — we serve **16384**) |

**KV cache quantization (`--cache-type-k/v q8_0`):** stores K/V in 8-bit; roofline planning factor **0.5×** on KV bytes. Held-out RSS with KV q8₀ + BF16 weights **~4.8 GiB** vs **~6.1 GiB** BF16 KV — consistent with lower KV footprint (task 118, stateless client).

### Other process memory

- **llama-server** + one slot (`-np 1`), Jinja template, tool schemas in system prompt.
- **Linux** page cache effects: weights are file-backed; peak RSS is the high-water of the server process (`device.peak_memory_bytes` in dashboard runs).

### 8 GB budget picture (baseline BF16, 16k context)

| Component | Order of magnitude |
|-----------|------------------|
| BF16 weights | ~3.8 GiB |
| KV at 16k | ~1.75 GiB |
| Server overhead | remainder to **~6.1 GiB** peak RSS observed |

---

## 3c — Is decode bandwidth-bound?

### Measured tok/s (@ ~4096 tokens, characterize sweep)

| Stack | Prefill tok/s | Decode tok/s | Peak RSS (GiB) |
|-------|--------------:|-------------:|---------------:|
| BF16 stateless | **1.45** | **0.50** | ~6.1 |
| KV K/V q8₀ (BF16 weights) | **1.37** | **0.99** | ~4.8 |
| Q8 weights stateless | **32.3** | **2.55** | ~5.2 |
| **Q8 + prompt cache** (primary) | **27.3** | **2.43** | ~4.9 |

Decode improves with **smaller weights** (Q8) and with **KV q8₀** on sweeps; session wall-clock on multi-turn **stateless** harness still dominated by full re-prefill unless **prompt cache** is enabled.

### Back-of-envelope bytes per decoded token

At decode, each new token touches essentially the **full weight tensor** plus **all prior KV**.

Rough order for BF16 @ 4096 context:

- Weights: **~3.8 GiB** read per token (single stream).
- KV: **4096 × 112 KiB ≈ 0.44 GiB** additional traffic (grows with context).

If decode = **0.50 tok/s**, naive **weights-only** traffic ≈ **0.50 × 3.8 ≈ 1.9 GiB/s**. Pi 5 LPDDR4X effective bandwidth is on the order of **~15–20 GB/s** shared across cores — **not** DRAM-pin saturated.

Dashboard roofline rows on BF16 sweep (@ 4096) label decode as **memory-binding** in the simplified model (`achieved_gbps` ~2.2 vs compute roof), but **utilization vs peak DRAM** stays low — the limit is **CPU/kernel efficiency** on 4× Cortex-A76 and BF16 paths, not “running out of wire bandwidth.”

After **Q8** weights, decode **~2.4–2.6 tok/s** at 4096: same story with **~2.1 GiB** weights — about **4–5×** faster decode vs BF16, matching smaller bytes/token rather than a hardware change.

### Prefill vs decode

Prefill processes **many prompt tokens in parallel** (higher tok/s on sweeps, especially Q8). Decode is **one token at a time** — always slower per-token and more sensitive to weight size and KV length.

### What we report for the handout

1. **Memory:** weights + KV formula + measured RSS per stack (table above).
2. **Bandwidth narrative:** decode throughput vs weight bytes; not at DRAM ceiling; Q8 and caching are the practical levers.
3. **Evidence paths:** `results/baseline/history/*/characterization.json`, `docs/data/dashboard.json` sweep runs, [Presentation.md § Task 3 summary](Presentation.md#task-3-summary-bandwidth-and-memory-for-the-handout).

**Tasks 3b and 3c write-up:** complete (this document).