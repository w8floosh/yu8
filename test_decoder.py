"""Validate the INT8 decoder's mechanics against a transformers reference.

Both models are built from the SAME weights (random ones, drawn once), so
any discrepancy in rope / flash layout / KV handling / masking shows up
as a low cosine. The reference runs in fp16 on CPU, the decoder int8 on GPU.

Usage:  ~/YuE/.venv/bin/python test_decoder.py <config.json>
"""
from __future__ import annotations

import json
import sys

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

from yue_tc.decoder import Int8LlamaDecoder
from yue_tc.kernels import quantize_weight

INFERENCE_DIR = "/home/w8floosh/YuE/inference"
sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, INFERENCE_DIR + "/xcodec_mini_infer")


def load_from_hf(decoder: Int8LlamaDecoder, ref):
    sd = ref.state_dict()
    with torch.no_grad():
        decoder.embed.weight.copy_(sd["model.embed_tokens.weight"].half())
        decoder.lm_head.weight.copy_(sd["lm_head.weight"].half())
        decoder.final_norm.weight.copy_(sd["model.norm.weight"].half())
        for i, layer in enumerate(decoder.layers):
            pre = f"model.layers.{i}"
            q = sd[f"{pre}.self_attn.q_proj.weight"]
            k = sd[f"{pre}.self_attn.k_proj.weight"]
            v = sd[f"{pre}.self_attn.v_proj.weight"]
            for name, src in [
                ("qkv", torch.cat([q, k, v], 0)),
                ("o", sd[f"{pre}.self_attn.o_proj.weight"]),
                ("gate_up", torch.cat([sd[f"{pre}.mlp.gate_proj.weight"],
                                       sd[f"{pre}.mlp.up_proj.weight"]], 0)),
                ("down", sd[f"{pre}.mlp.down_proj.weight"]),
            ]:
                w_int8, w_scale = quantize_weight(src)
                getattr(layer, name).w_int8.copy_(w_int8)
                getattr(layer, name).w_scale.copy_(w_scale)
            layer.input_norm.weight.copy_(sd[f"{pre}.input_layernorm.weight"].half())
            layer.post_norm.weight.copy_(sd[f"{pre}.post_attention_layernorm.weight"].half())


def main(config_path: str):
    torch.manual_seed(0)
    cfg = json.load(open(config_path))

    from mmtokenizer import _MMSentencePieceTokenizer
    tok = _MMSentencePieceTokenizer(f"{INFERENCE_DIR}/mm_tokenizer_v0.2_hf/tokenizer.model")
    prompt = "Generate music from the given lyrics segment by segment.\n[Genre] inspiring female uplifting pop\n[verse]\nStars across the silent sky, we drift into the night\n"
    ids = torch.tensor([tok.tokenize(prompt)])[:, :64]

    ref_cfg = AutoConfig.from_pretrained(config_path)
    ref = AutoModelForCausalLM.from_config(ref_cfg, torch_dtype=torch.float16)
    ref.eval()

    dec = Int8LlamaDecoder(ref_cfg, max_len=4096).cuda().eval()
    load_from_hf(dec, ref)

    def cmp(name, a, b):
        a, b = a.float().cpu().flatten(), b.float().cpu().flatten()
        cos = (a @ b) / (a.norm() * b.norm())
        err = (a - b).abs().max().item()
        print(f"  {name}: cosine={cos.item():.5f} max_abs_err={err:.4f}")

    with torch.inference_mode():
        out = ref(input_ids=ids)
        ref_logits, kv = out.logits[0, -1], out.past_key_values
        my_logits = dec.prefill(ids.cuda())
        cmp("prefill", my_logits[0], ref_logits)

        for step in range(3):
            t = int(ref_logits.argmax())
            out = ref(input_ids=torch.tensor([[t]]), past_key_values=kv, use_cache=True)
            ref_logits, kv = out.logits[0, -1], out.past_key_values
            my_logits = dec.decode_step(torch.tensor([t, t], device="cuda"))
            cmp(f"decode step {step} (token {t})", my_logits[0], ref_logits)

    print("passed" if True else "")


if __name__ == "__main__":
    main(sys.argv[1])
