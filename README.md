# yue-tc-int8

**TensorCore INT8 inference for YuE (lyrics → full song with vocals), tuned for the RTX 3080 Ti (12 GB).**

This project is a from-scratch inference engine for the stage-1 model of
[YuE](https://github.com/multimodal-art-projection/YuE) ("乐", HKUST/M-A-P's
open full-song music generation model), plus a reworked stage-2 refinement
loop. It replaces the stock `transformers` + `bitsandbytes` path — which
starved the GPU at ~35% utilization — with fused INT8 tensor-core kernels,
a static KV cache, CUDA-graph decode, and fused classifier-free guidance.
Measured result: **~10× faster stage-1 token generation** on the same GPU
(42.8 tok/s vs ~4 tok/s), with identical math (validated against the fp16
reference, cosine ≥ 0.96 through 32 layers — the residual gap is INT8
quantization error, by design).

---

## Why this exists

YuE stage-1 (7B, lyrics → music tokens) generates tokens one at a time.
The stock pipeline was slow for structural reasons, not because of the GPU:

1. **bitsandbytes INT8 dispatch** — every one of the 224 matrix multiplies
   per step went through Python-heavy quant-state management and separate
   quantize → matmul → dequantize kernel launches. One CPU core was pegged
   at 100% while the GPU idled at ~35%.
2. **CFG guidance ran the model twice per token** — HF's
   `UnbatchedClassifierFreeGuidanceLogitsProcessor` performs a second,
   separate forward pass (with its own KV cache) every step.
3. **Per-token Python logits processing** — a repetition-penalty loop over
   the full 83,968-token vocabulary plus two block-range masks, every step.
4. **Stage 2 ran one `generate()` call per audio frame** — ~2,000 separate
   calls for a 60 s track, each re-prefixing the growing prompt.

This project fixes all four. It is not a generic GGUF runner; it is a
single-model engine with the exact shapes, precision, and sampling behavior
of YuE stage-1.

## The optimizations

### 1. Fused Triton IMMA kernels (`yue_tc/kernels.py`)

Every linear layer is one Triton kernel that does all three jobs in a
single launch:

- **pass 1** — per-token activation quantization (symmetric INT8),
- **pass 2** — INT8 × INT8 → INT32 matrix multiply on the tensor cores
  (`mma.m16n8k32`, 2× the dense FP16 rate on GA102),
- **epilogue** — scale, bias, and fp16 conversion.

Weights are pre-quantized once (per-output-channel scale) by `convert.py`.
The q/k/v projections are fused into one weight block and one kernel; the
MLP gate/up projections likewise (7 kernels/layer → 4).

*Why not bitsandbytes?* bnb's mixed-INT8 path is not TensorCore-efficient
and its per-matmul Python dispatch is the measured bottleneck. *Why not
`torch._int_mm`?* it caps at ~28 TFLOPS on Ampere and requires M > 16,
which forces wasteful padding on decode steps. See `bench.py` results.

### 2. Fused classifier-free guidance (`yue_tc/decoder.py`)

CFG runs both branches — conditional and unconditional — in **one** forward
per step, batched as batch=2. The unconditional branch starts from the last
prompt token (exactly HF's semantics); RoPE attention depends only on
relative positions, so the shared decode step is mathematically identical
to two separate model calls.

### 3. Static KV cache + CUDA graph decode

The KV cache is pre-allocated at fixed size
(`[layers, 2, max_len, 4 kv-heads, 128]` — GQA makes it tiny: ~1 GB at
max_len 8192, both branches). Fixed shapes make the entire decode step
capturable into a **CUDA graph**: per-token CPU work drops to a copy +
`graph.replay()` + sampling. Attention uses `flash_attn_with_kvcache`
(GQA 32/4).

> **Known quirk:** the `flash_attn_with_kvcache` rotary path in the
> sm_86 build (compiled locally — official wheels only ship sm_80/sm_90)
> writes garbage keys. The no-rotary path is exact, so RoPE is applied in
> Python (verified 1.0 vs HF) and flash is called without rotary args.

### 4. Vectorized logits processors (`run_infer.py`)

Repetition penalty and block-range masking are tensor ops over the unique
seen tokens instead of Python loops over the full 83,968 vocab. Bit-identical
math to the stock processors.

### 5. Reworked stage 2

The stock stage-2 refinement called `model.generate()` once per audio frame
(teacher-forced, 7 tokens each) — thousands of calls, each re-prefixing the
whole prompt. This engine runs one continuous loop: prefill once, then per
frame a forced codebook token + 7 greedy decode steps, carrying the KV
cache throughout. Same tokens, ~5× fewer calls and no re-prefix.

**Batching across tracks and segments** (inspired by
[YuE-UI](https://github.com/joeljuvel/YuE-UI)): all 6 s segments from *both*
tracks are collected into one pool and processed in batches sized by the KV
budget (default 4), instead of 2-chunks per track. Trailing partial segments
are silence-padded to 300 frames (instead of being dropped) and trimmed
after generation, avoiding the short-batch quality degradation. Logits are
window-sliced (`[46358:53526)`) instead of masked before argmax.

**Stage-2 INT8 engine**: the stage-2 model (a 1B Llama, 32 layers) can run
through the *same* decoder engine as stage 1 (`--stage2-int8-ckpt`).
This matters on Ampere: bf16 has no native tensor cores (emulated path),
and the stock transformers loop keeps a CPU core busy between steps. INT8
tensor cores + CUDA-graph decode fix both, cutting stage 2 from ~5 min to
~2.5 min for both tracks of a 60 s song.

## Results (measured on RTX 3080 Ti, 12 GB)

### Per-linear microbenchmark (`bench.py`) — decode step, M=1

| projection        | this engine | bitsandbytes | speedup |
|-------------------|-------------|--------------|---------|
| q/k/v (fused)     | ~0.08 ms    | ~0.28 ms     | ~3.4×   |
| o_proj            | ~0.07 ms    | ~0.27 ms     | ~2.8×   |
| gate/up (fused)   | ~0.09 ms    | ~0.44 ms     | ~4.9×   |
| down_proj         | ~0.18 ms    | ~0.42 ms     | ~2.4×   |

(At prefill scale M=4096 the kernel reaches 53–100 TFLOPS vs bnb's
1.6–4.6 ms per call.) Output cosine vs fp16 reference: **0.9995**.

### End-to-end stage-1 (`bench_decoder.py`, real INT8 checkpoint)

| path                        | tokens/s |
|-----------------------------|----------|
| stock YuE (bnb INT8 + CFG)  | ~4       |
| this engine (CUDA graph)    | **42.8** |

Prefill of a 51-token prompt: ~0.58 s. Per-step budget: ~23 ms (memory
bandwidth-bound: 6.2 GB of INT8 weights are read once per token).

### Stage-2 refinement (60 s track, batch 2)

- stock loop: > 8 min for the first track without completing;
- this engine, per-track batching (batch 2, bf16): **~4.8 min per track**;
- cross-track batching (batch 4, bf16): **~5 min for BOTH tracks**;
- **INT8 engine + CUDA graph (batch 4): ~2.5 min for BOTH tracks** —
  including decode, mix, vocoder and post-processing, with 0 out-of-range
  codec codes (same output as the bf16 path).

Why stage 2 was slow despite plenty of VRAM: bf16 has no native tensor
cores on Ampere (emulated matmul), and the stock transformers per-step
glue kept the CPU busy while the GPU idled (~75% util at 11.5 GB VRAM).
The INT8 engine removes both.

### Comparison with YuE-UI (EXL2/ExLlamaV2)

[YuE-UI](https://github.com/joeljuvel/YuE-UI) runs stage 1 through
ExLlamaV2 with EXL2 4-bit weights. We adopted from it the stage-2
cross-segment batching, silence padding, and window-sliced argmax (above),
but did not adopt the ExLlamaV2 runtime itself:

- **Precision**: EXL2 4-bit is lower precision than this engine's INT8;
- **Install friction**: its wheels target torch 2.6/cu124 (this engine:
  torch 2.7.1/cu126) and require converting checkpoints to EXL2 format;
- **CFG**: its mask+position-offset CFG trick is built around ExLlama's
  position-aware attention; this engine's fused batch-2 CFG already has
  exact HF semantics with less KV cache.

### Correctness

`test_decoder.py` compares this engine against the fp16 transformers
reference on identical (random) weights, layer by layer:

```
prefill:         cosine 0.9636
decode step 0:   cosine 0.9626
decode step 1:   cosine 0.9609
decode step 2:   cosine 0.9631
```

The ~0.96 level is INT8 quantization error accumulated through 32 layers
(no attention/KV/logits drift).

## Requirements

- Linux, NVIDIA GPU with **sm_86 or better** (developed on RTX 3080 Ti)
- 12 GB VRAM (default KV budget: 8192 tokens/branch; 16k needs the GPU to
  itself)
- The existing YuE environment: Python 3.10, `torch 2.7.1+cu126`,
  `flash-attn 2.7.4` (sm_86 build), bitsandbytes (for the stock baseline
  only), huggingface_hub — see `~/YuE` (the upstream repo) for setup.

## How to use

### 1. Convert the checkpoint

Download the original fp16 stage-1 weights (gated: license + HF token in
`~/.cache/huggingface/token`) and quantize:

```bash
huggingface-cli download m-a-p/YuE-s1-7B-anneal-en-cot --local-dir models/fp16-s1
python convert.py --fp16-dir models/fp16-s1 \
    --out models/yue-s1-7b-cot-int8.safetensors \
    --config models/fp16-s1/config.json
# optional: rm -rf models/fp16-s1   # 12.4 GB freed; only the INT8 ckpt is needed
```

```bash
python convert.py --fp16-dir <dir of m-a-p/YuE-s2-1B-general> \
    --out models/s2/yue-s2-1b-int8.safetensors \
    --config <dir>/config.json
```

### 2. Generate a song

```bash
python run_infer.py \
    --int8-ckpt models/yue-s1-7b-cot-int8.safetensors \
    --stage2-int8-ckpt models/s2/yue-s2-1b-int8.safetensors \
    --genre_txt /path/to/YuE/prompt_egs/genre.txt \
    --lyrics_txt /path/to/YuE/prompt_egs/lyrics.txt \
    --run_n_segments 2 \
    --max_new_tokens 3000 \
    --seed 42 \
    --output_dir output
```

(Without `--stage2-int8-ckpt`, stage 2 falls back to the stock bf16 model
given by `--stage2_model` — slower but useful for cross-checking.)

The full pipeline runs: stage-1 (this engine) → stage-2 refinement →
codec decode → vocal/instrumental mix → vocoder upsampling →
low-frequency energy-matched post-processing. Outputs land under
`output/stage1`, `output/stage2`, `output/recons`, `output/vocoder`.

Useful flags:

- `--skip-stage1` — reuse saved stage-1 tracks (stage-2 iteration).
- `--no-cuda-graph` — disable CUDA-graph decode.
- `--kv-max-len` — static KV length per branch (default 8192).
- `--stage2_batch_size` — frames processed in parallel in stage 2.

### 3. Benchmarks and tests

```bash
python bench.py                      # per-linear microbenchmark
python bench_decoder.py models/yue-s1-7b-cot-int8.safetensors   # end-to-end tok/s
python test_decoder.py models/config.json                       # correctness vs fp16
```

## Layout

```
yue_tc/
  kernels.py      # fused Triton INT8 IMMA linear (the core kernel)
  decoder.py      # INT8 Llama decoder: prefill, decode step, CUDA graph
convert.py        # fp16 checkpoint -> INT8 checkpoint
run_infer.py      # full YuE pipeline (stage-1 engine + stage-2 loop + codec)
bench.py          # per-linear microbenchmark vs bnb / fp16
bench_decoder.py  # end-to-end stage-1 speed test
test_decoder.py   # correctness vs the fp16 transformers reference
models/           # INT8 checkpoint + config (generated, not committed)
output/           # generation results (not committed)
```

## AI disclaimer

This project is a tool for AI-assisted music creation. Please note:

- **Model outputs**: songs generated with YuE (including via this engine)
  are AI-generated. The YuE authors encourage artists to use and
  commercialize outputs, with attribution ("YuE by HKUST/M-A-P") and
  transparent labeling (e.g. "AI-generated", "AI-assisted").
- **Originality**: it is the creator's responsibility to ensure works
  derived from generated outputs do not plagiarize or unlawfully reproduce
  existing material.
- **No guarantee**: generated audio may contain artifacts, off-key vocals,
  or other imperfections; results vary with prompt quality, seed, and
  quantization.

## License

Apache License 2.0 — compatible with the YuE code and model weights, which
are Apache 2.0. See [LICENSE](LICENSE).

The `xcodec_mini_infer` codec used by `run_infer.py` lives in the upstream
YuE repository and is governed by its own terms.

## Credits & references

- [YuE — Scaling Open Foundation Models for Long-Form Music Generation](https://github.com/multimodal-art-projection/YuE) (HKUST / M-A-P, Apache 2.0)
- [flash-attn](https://github.com/Dao-AILab/flash-attention) (BSD-3)
- [Triton](https://github.com/triton-lang/triton) (MIT)
