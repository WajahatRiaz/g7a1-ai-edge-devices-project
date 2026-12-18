# Cursor Cloud prompt: build `imatrix.gguf`

Copy everything below into **Cursor Cloud** (host build; Pi only measures afterward).

---

Build **`qwen3-1.7b.imatrix.gguf`** for my AI624 A1 project.

Clone **https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project** (`main`, with submodules). This is the Long Context Tool-Calling Agent repo; I need the **importance matrix** file for Q4_K_M quantization on a Raspberry Pi later.

**Do on this cloud machine (not the Pi):**

1. `git clone --recurse-submodules https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project.git && cd g7a1-ai-edge-devices-project`
2. Run `./setup.sh` (or build `llama-imatrix` from `third_party/llama.cpp`).
3. Ensure `models/qwen3-1.7b-f16.gguf` exists — if not, run `./scripts/convert_fp16.sh` from `models/qwen3-1.7b-bf16.gguf`, or follow the README to obtain the BF16/F16 GGUF.
4. Run `./scripts/build_imatrix.sh`
   - Uses `scripts/build_imatrix_corpus.py` (BFCL train trajectories) and writes **`models/qwen3-1.7b.imatrix.gguf`**.
   - Defaults: `-c 512`, `IMATRIX_CHUNKS=128`, source model `models/qwen3-1.7b-f16.gguf`.
5. Optionally also produce the quantized model for Pi:

   ```bash
   IMATRIX=models/qwen3-1.7b.imatrix.gguf ./scripts/quantize_weights.sh Q4_K_M \
     models/qwen3-1.7b-f16.gguf models/qwen3-1.7b-q4_k_m_imatrix.gguf
   ```

**Reproducibility — report back:**

- `git rev-parse HEAD` and `git -C third_party/llama.cpp rev-parse HEAD`
- `sha256sum` on `qwen3-1.7b.imatrix.gguf` (and `q4_k_m_imatrix.gguf` if built)
- Wall-clock time for `build_imatrix.sh`
- File sizes and full paths

**Do not** commit large binaries to git. **Do not** run the full `phase_a2_quant_extras.sh` unless I ask.

**Deliverables I need to download:** `models/qwen3-1.7b.imatrix.gguf` and preferably `models/qwen3-1.7b-q4_k_m_imatrix.gguf`.

Tell me how to download them and give an `scp` one-liner to copy them to my Pi at `~/g7a1-ai-edge-devices-project/models/`.

---

## After download: copy to the Pi

```bash
scp qwen3-1.7b.imatrix.gguf qwen3-1.7b-q4_k_m_imatrix.gguf \
  wajahat@YOUR_PI:~/g7a1-ai-edge-devices-project/models/
```

## Pi measurement (run on the Pi, not in Cloud)

```bash
./scripts/week2_run_experiment.sh configs/experiments/q4_k_m_imatrix.yaml
```

Compare to the existing plain Q4 run (`configs/experiments/q4_k_m.yaml`).