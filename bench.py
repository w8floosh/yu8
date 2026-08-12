"""Microbenchmark: TensorCore INT8 linear vs bitsandbytes vs FP16, YuE shapes.

Run:  ../YuE/.venv/bin/python bench.py          (uses the YuE venv: has bitsandbytes)
"""
from __future__ import annotations

import sys
import time

import torch

from yue_tc.kernels import Int8Linear
from yue_tc.quant_linear import Int8TensorCoreLinear

# (name, in_features, out_features) for YuE s1-7B
SHAPES = [
    ("q_proj 4096x4096", 4096, 4096),
    ("k_proj 4096x512", 4096, 512),
    ("o_proj 4096x4096", 4096, 4096),
    ("gate/up 4096x11008", 4096, 11008),
    ("down 11008x4096", 11008, 4096),
]
BS = [1, 64, 4096]


def bench(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    dev = "cuda"
    torch.manual_seed(0)
    print(f"{'shape':<22}{'M':>6} | {'tc-int8':>12} {'triton':>12} {'bnb-int8':>12} {'fp16':>12} | {'triton TFLOPS':>12} {'tri/Tc':>7}")
    for name, k, n in SHAPES:
        w = (torch.randn(n, k, device=dev) * 0.02).half()

        # --- our TensorCore int8 linear (torch._int_mm) ---
        tc = Int8TensorCoreLinear(k, n, bias=True).to(dev)
        tc.set_weight(w, torch.zeros(n, dtype=torch.float16, device=dev))

        # --- our Triton IMMA linear ---
        tr = Int8Linear(k, n, bias=False).to(dev)
        tr.set_weight(w)

        # --- bitsandbytes int8 linear ---
        try:
            import bitsandbytes as bnb
            bnb_layer = bnb.nn.Linear8bitLt(k, n, bias=True, has_fp16_weights=True)
            bnb_layer = bnb_layer.to(dev).half()
            with torch.no_grad():
                bnb_layer.weight.copy_(w)
        except Exception as e:  # noqa: BLE001
            print(f"  bnb unavailable: {e}")
            bnb_layer = None

        # --- fp16 reference ---
        ref = torch.nn.Linear(k, n, bias=True).to(dev).half()
        with torch.no_grad():
            ref.weight.copy_(w)

        for m in BS:
            x = (torch.randn(m, k, device=dev) * 0.02).half()
            iters = 200 if m <= 64 else 20
            t_tc = bench(lambda: tc(x), iters)
            t_tr = bench(lambda: tr(x), iters)
            t_ref = bench(lambda: ref(x), iters)
            t_bnb = bench(lambda: bnb_layer(x), iters) if bnb_layer else float("nan")
            flops = 2 * m * k * n
            print(f"{name:<22}{m:>6} | {t_tc*1e3:>9.3f}ms {t_tr*1e3:>9.3f}ms {t_bnb*1e3:>9.3f}ms {t_ref*1e3:>9.3f}ms | {flops/t_tr/1e12:>11.1f} {t_tc/t_tr if t_tr == t_tr else float('nan'):>6.2f}x")

    # correctness: compare our int8 output to fp16 reference (cosine / max err)
    print("\ncorrectness (vs fp16 reference):")
    k, n = 4096, 4096
    w = (torch.randn(n, k, device=dev) * 0.02).half()
    tc = Int8TensorCoreLinear(k, n, bias=False).to(dev)
    tc.set_weight(w)
    ref = torch.nn.Linear(k, n, bias=False).to(dev).half()
    with torch.no_grad():
        ref.weight.copy_(w)
    x = (torch.randn(64, k, device=dev) * 0.02).half()
    with torch.no_grad():
        out_tc = tc(x)
        out_ref = ref(x)
    cos = torch.nn.functional.cosine_similarity(out_tc.flatten(), out_ref.flatten(), dim=0).item()
    err = (out_tc - out_ref).abs().max().item()
    print(f"  cosine={cos:.5f}  max_abs_err={err:.4f}  (int8 symmetric, expected ~0.99 / ~1e-2)")


if __name__ == "__main__":
    sys.exit(main())
