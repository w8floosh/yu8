# yu8

**INT8 TensorCore inference engine for YuE — lyrics to full songs with vocals.**

`yu8` is a performance-oriented reimplementation of the YuE music generation
pipeline, building on two existing YuE implementations and improving both:

- **[alisson-anjos/YuE-Interface](https://github.com/alisson-anjos/YuE-Interface)**
  — the codebase we started from (itself a fork of the official
  [m-a-p/YuE](https://github.com/multimodal-art-projection/YuE)); and
- **[joeljuvel/YuE-UI](https://github.com/joeljuvel/YuE-UI)** — a Gradio UI
  with EXL2/ExLlamaV2 quantization and a smarter stage-2 loop (whose batching
  ideas we adopted).

From YuE-Interface (and, through it, the official implementation) we kept
the exact model semantics, token handling, and the full codec → mix →
vocoder → post-processing chain; from YuE-UI we took stage-2 segment
batching, silence padding, and window-sliced argmax. Everything in between —
the actual inference hot paths — is new.

**Hardware scope.** This project was developed and optimized for a single
GPU: **NVIDIA RTX 3080 Ti (Ampere, sm_86, 12 GB)**. It *runs* on any other
modern GPU — and on CPU — but the accelerations (INT8 tensor-core kernels,
CUDA-graph decode) only apply where the hardware supports them. On other
architectures the engine automatically falls back to portable paths (fp16
matmul, PyTorch SDPA, no graphs) — same math, just slower. See
[Portability](#portability).

---

## What was improved, and by how much

Measured on the RTX 3080 Ti, 12 GB, for a 2-segment (~60 s) song:

| stage | stock (m-a-p/YuE) | this engine | speedup |
|---|---|---|---|
| stage-1 tokens (7B) | ~4 tok/s (bnb INT8) | **~43 tok/s** (INT8 TC + CUDA graph) | ~10× |
| stage-2 (1B refinement) | >8 min, never finished a track | **~2.5 min both tracks** | >6× |
| end-to-end 60 s song | — | **~4 min** | — |

Correctness is validated against the fp16 reference on identical weights
(cosine ≥ 0.96 through 32 layers; the residual gap is INT8 quantization
error — no attention/KV/logits drift).

### The optimizations

1. **Fused Triton INT8 kernels** (`yue_tc/kernels.py`) — every linear layer
   is one kernel launch: per-token activation quantization, INT8 × INT8 →
   INT32 tensor-core matmul (`mma.m16n8k32`, 2× the dense FP16 rate on
   Ampere), and the scale/bias fp16 epilogue. The q/k/v and gate/up
   projections are fused into single weight blocks (7 kernels/layer → 4).
   Weights are pre-quantized once by `convert.py`.
2. **Fused classifier-free guidance** — both CFG branches run as batch=2 in
   one forward per step (identical math to HF's two separate model calls).
3. **Static KV cache + CUDA graph decode** — the KV cache is pre-allocated
   (GQA keeps it small), so the whole per-token step has fixed shapes and is
   captured into a CUDA graph: per-token CPU work collapses.
4. **Vectorized logits processors** — repetition penalty and block-range
   masking are tensor ops over the seen tokens instead of Python loops over
   the 84k-token vocabulary.
5. **Reworked stage 2** — one continuous teacher-forced decode loop with KV
   reuse (stock: one `generate()` call per audio frame, each re-prefixing
   the prompt). Segments from *both* tracks are batched together within the
   KV budget; trailing partial segments are silence-padded instead of
   dropped; the allowed token window is sliced out of the logits rather
   than masked.
6. **INT8 stage-2 engine** — the stage-2 model (1B) runs through the *same*
   kernels and CUDA graph as stage 1. This matters on Ampere specifically:
   bf16 has no native tensor cores there (emulated matmul), and stock
   transformers kept a CPU core busy between steps.

### What we deliberately did *not* take from YuE-UI

YuE-UI's main speed play is running stage 1 through **ExLlamaV2** with EXL2
**4-bit** weights. We rejected that for this project: 4-bit is lower
precision than this engine's INT8, its wheels target torch 2.6/cu124 (this
project: torch 2.7.1/cu126) and require converting checkpoints to EXL2
format, and its CFG trick is coupled to ExLlama internals. The parts we did
adopt (batching, padding, logit slicing) are listed above.

---

## Portability

A runtime capability probe (`yue_tc/backends.py`) decides, once per
process, which backend actually works on the current device:

| capability | used when | fallback |
|---|---|---|
| Triton INT8 IMMA kernels | Ampere+ (sm_80+) with working Triton | `torch._int_mm` INT8 → fp16 matmul |
| flash-attn (GQA kv-cache) | imports and launches on this GPU | PyTorch SDPA |
| CUDA graphs | capture succeeds | plain per-step decode |

The fp16 fallback reconstructs fp16 weights from the INT8 checkpoint
(lossy but functional). Overrides for testing: `YUE_TC_INT8=off`,
`YUE_TC_ATTN=sdpa`, `YUE_TC_NO_GRAPHS=1`.

Measured fallback cost on the 3080 Ti (forced): SDPA + no graphs drops
stage-1 decode from ~43 to ~17 tok/s — same outputs, slower. On GPUs where
the optimizations are unsupported the engine simply runs without them.

Note: the 7B stage-1 model is 12.4 GB in fp16 — on a 12 GB card only the
INT8 form fits. Use `--kv-max-len` to trade context length for VRAM headroom.

---

## Requirements

- Linux, Python 3.10, `torch 2.7.1+cu126` (or a matching setup), huggingface_hub
- flash-attn 2.7.4 (optional — SDPA fallback otherwise)
- An NVIDIA GPU for the fast path; anything for the fallback path
- 12 GB VRAM for the 7B model at the default KV budget (8192 tokens/branch)

## How to use

### 1. Convert checkpoints to INT8

```bash
# stage 1 (gated: license + HF token in ~/.cache/huggingface/token)
huggingface-cli download m-a-p/YuE-s1-7B-anneal-en-cot --local-dir models/fp16-s1
python convert.py --fp16-dir models/fp16-s1 \
    --out models/yue-s1-7b-cot-int8.safetensors \
    --config models/fp16-s1/config.json
# optional: rm -rf models/fp16-s1   # 12.4 GB freed; only the INT8 ckpt is needed

# stage 2 (optional but recommended; enables the INT8 stage-2 engine)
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

Outputs land under `output/stage1`, `output/stage2`, `output/recons`,
`output/vocoder`; the final mixed song is `output/*_mixed.mp3`.

Useful flags: `--skip-stage1` (reuse saved stage-1 tracks),
`--no-cuda-graph`, `--kv-max-len`, `--stage2_batch_size`.

### 3. Benchmarks and tests

```bash
python bench.py                                            # per-linear microbenchmark
python bench_decoder.py models/yue-s1-7b-cot-int8.safetensors   # stage-1 tok/s
python test_decoder.py models/config.json                  # correctness vs fp16
```

## Layout

```
yue_tc/
  backends.py     # runtime capability detection + fallback policy
  kernels.py      # fused Triton INT8 IMMA linear (+ int_mm / fp16 fallbacks)
  decoder.py      # INT8 Llama decoder: prefill, decode step, CUDA graph, SDPA fallback
convert.py        # fp16 checkpoint -> INT8 checkpoint (any Llama)
run_infer.py      # full YuE pipeline (stage-1 engine + stage-2 loop + codec)
bench.py          # per-linear microbenchmark
bench_decoder.py  # end-to-end stage-1 speed test
test_decoder.py   # correctness vs the fp16 transformers reference
models/           # INT8 checkpoints + configs (generated, not committed)
output/           # generation results (not committed)
```

## AI disclaimer

This entire codebase was generated by AI. Verify before relying on it.

## License

Apache License 2.0 — compatible with the YuE code and model weights, which
are Apache 2.0. See [LICENSE](LICENSE). The `xcodec_mini_infer` codec used
by `run_infer.py` lives in the upstream YuE repository and is governed by
its own terms.

## Credits

- [YuE-Interface](https://github.com/alisson-anjos/YuE-Interface) — the base this project started from (fork of the official YuE)
- [YuE — Scaling Open Foundation Models for Long-Form Music Generation](https://github.com/multimodal-art-projection/YuE) (HKUST / M-A-P, Apache 2.0)
- [YuE-UI](https://github.com/joeljuvel/YuE-UI) (stage-2 batching ideas)
- [flash-attn](https://github.com/Dao-AILab/flash-attention) (BSD-3)
- [Triton](https://github.com/triton-lang/triton) (MIT)
