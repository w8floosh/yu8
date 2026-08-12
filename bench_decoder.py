"""Stage-1 speed benchmark with the real INT8 checkpoint.

Usage: ~/YuE/.venv/bin/python bench_decoder.py models/yue-s1-7b-cot-int8.safetensors [--no-graph]
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

sys.path.insert(0, "/home/w8floosh/YuE/inference")
from mmtokenizer import _MMSentencePieceTokenizer

from yue_tc.decoder import Int8LlamaDecoder
from run_infer import block_mask_mask, apply_processors, sample_token


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--tokens", type=int, default=100)
    p.add_argument("--guidance", type=float, default=1.5)
    args = p.parse_args()

    tok = _MMSentencePieceTokenizer("/home/w8floosh/YuE/inference/mm_tokenizer_v0.2_hf/tokenizer.model")
    prompt = ("Generate music from the given lyrics segment by segment.\n[Genre] "
              "inspiring female uplifting pop airy vocal electronic\n[verse]\n"
              "Stars across the silent sky, we drift into the night\n[soa]")
    ids = torch.tensor([tok.tokenize(prompt)])[:, :128]

    dec = Int8LlamaDecoder.from_ckpt(args.ckpt, max_len=8192).cuda().eval()
    mask = block_mask_mask(dec.cfg.vocab_size, [(0, 32002), (32016, 32016)], "cuda")

    L = ids.shape[1]
    t0 = time.perf_counter()
    logits = dec.prefill(ids.cuda())
    merged = (args.guidance * logits[0] - (args.guidance - 1.0) * logits[1]).contiguous()
    merged = apply_processors(merged, ids.cuda()[0], 1.1, mask)
    t1 = time.perf_counter()
    print(f"prefill ({L} tok): {(t1 - t0) * 1000:.0f} ms")

    tok_t = torch.empty(2, dtype=torch.int64, device="cuda")
    gen = [sample_token(merged, 0.93, 1.0)]
    hist = ids.cuda()[0]

    if not args.no_graph:
        dec.warmup_decode(3)
        dec.seqlens.copy_(torch.tensor([L, 1], dtype=torch.int32, device="cuda"))
        dec.capture_graph()

    # warmup the decode path (graph or not)
    for _ in range(5):
        tok_t.fill_(gen[0])
        if dec.graph is not None:
            logits = dec.replay_step(tok_t)
        else:
            logits = dec.decode_step(tok_t)

    t0 = time.perf_counter()
    for _ in range(args.tokens):
        tok_t.fill_(gen[-1])
        if dec.graph is not None:
            logits = dec.replay_step(tok_t)
        else:
            logits = dec.decode_step(tok_t)
        merged = (args.guidance * logits[0] - (args.guidance - 1.0) * logits[1]).contiguous()
        merged = apply_processors(merged, hist, 1.1, mask)
        gen.append(sample_token(merged, 0.93, 1.0))
        hist = torch.cat([hist, tok_t[:1]])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"decode {args.tokens} tokens: {dt:.2f}s -> {args.tokens / dt:.1f} tok/s "
          f"({dt / args.tokens * 1000:.1f} ms/tok)  [graph={dec.graph is not None}]")

    # sanity: token distribution (codec tokens should dominate, not specials)
    import collections
    c = collections.Counter(gen)
    print(f"unique tokens: {len(c)}; top5: {c.most_common(5)}; in-vocab: {all(0 <= t < dec.cfg.vocab_size for t in gen)}")


if __name__ == "__main__":
    main()
