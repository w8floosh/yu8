"""Convert a fp16/bf16 Llama checkpoint (YuE stage-1 or stage-2) to INT8.

    python convert.py --fp16-dir <dir with safetensors shards + config.json> \
                      --out models/yue-s1-7b-cot-int8.safetensors

The output is a single safetensors with:
  - fused q/k/v and gate/up INT8 weights ([K, N] + per-column scales),
  - fp16 embeddings, norms, and lm_head.
Run on CPU (64GB RAM is enough); nothing goes to the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import torch
from safetensors.torch import load_file, save_file

from yue_tc.kernels import quantize_weight


def convert(fp16_dir: str, out_path: str):
    index_path = os.path.join(fp16_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        index = json.load(open(index_path))
        shards = sorted(set(index["weight_map"].values()))
    else:
        shards = sorted(f for f in os.listdir(fp16_dir) if f.endswith(".safetensors"))
        if not shards:
            raise FileNotFoundError("no safetensors in fp16 dir")

    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        print(f"loading {shard}")
        state.update(load_file(os.path.join(fp16_dir, shard)))

    layers = max(int(m.group(1)) for k in state for m in [re.match(r"model\.layers\.(\d+)\.", k)] if m) + 1
    print(f"layers: {layers}")

    out: dict[str, torch.Tensor] = {}
    out["embed.weight"] = state["model.embed_tokens.weight"].half().contiguous()
    out["lm_head.weight"] = state["lm_head.weight"].half().contiguous()
    out["final_norm.weight"] = state["model.norm.weight"].half().contiguous()

    for i in range(layers):
        pre = f"model.layers.{i}"
        q = state[f"{pre}.self_attn.q_proj.weight"]
        k = state[f"{pre}.self_attn.k_proj.weight"]
        v = state[f"{pre}.self_attn.v_proj.weight"]
        w_int8, w_scale = quantize_weight(torch.cat([q, k, v], dim=0))
        out[f"layers.{i}.qkv.w_int8"] = w_int8
        out[f"layers.{i}.qkv.w_scale"] = w_scale

        w_int8, w_scale = quantize_weight(state[f"{pre}.self_attn.o_proj.weight"])
        out[f"layers.{i}.o.w_int8"] = w_int8
        out[f"layers.{i}.o.w_scale"] = w_scale

        g = state[f"{pre}.mlp.gate_proj.weight"]
        u = state[f"{pre}.mlp.up_proj.weight"]
        w_int8, w_scale = quantize_weight(torch.cat([g, u], dim=0))
        out[f"layers.{i}.gate_up.w_int8"] = w_int8
        out[f"layers.{i}.gate_up.w_scale"] = w_scale

        w_int8, w_scale = quantize_weight(state[f"{pre}.mlp.down_proj.weight"])
        out[f"layers.{i}.down.w_int8"] = w_int8
        out[f"layers.{i}.down.w_scale"] = w_scale

        out[f"layers.{i}.input_norm.weight"] = state[f"{pre}.input_layernorm.weight"].half().contiguous()
        out[f"layers.{i}.post_norm.weight"] = state[f"{pre}.post_attention_layernorm.weight"].half().contiguous()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_file(out, out_path)
    print(f"saved {out_path} ({sum(v.numel() for v in out.values()) / 1e9:.2f}G elements)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fp16-dir", required=True, help="dir with the original safetensors + config.json")
    p.add_argument("--out", default="models/yue-s1-7b-cot-int8.safetensors")
    p.add_argument("--config", help="model config.json to copy next to the output (default: from fp16-dir)")
    args = p.parse_args()
    convert(args.fp16_dir, args.out)
    import shutil
    src = args.config or os.path.join(args.fp16_dir, "config.json")
    dst = os.path.join(os.path.dirname(args.out), "config.json")
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"copied config -> {dst}")
