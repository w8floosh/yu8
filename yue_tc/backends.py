"""Runtime capability detection: use the fastest backend that actually
works on the current device, falling back gracefully otherwise.

Policy (per the project rules):
  - Triton INT8 IMMA kernels  -> Ampere+ (sm_80+) with working Triton
  - torch._int_mm INT8        -> Ampere+ (fallback if Triton is unusable)
  - fp16 dequantized weights  -> anything else (works on every GPU, and CPU)
  - flash-attn                -> only if it imports AND launches on this GPU
  - torch SDPA                -> always available fallback
  - CUDA graphs               -> only if capture succeeds

Overrides for testing / unusual setups (env vars):
  YUE_TC_INT8=off            force the fp16 path
  YUE_TC_ATTN=sdpa           force SDPA attention
  YUE_TC_NO_GRAPHS=1         disable CUDA graphs
"""
from __future__ import annotations

import functools
import os

import torch


def _probe_triton_int8(dev: torch.device) -> bool:
    import triton
    import triton.language as tl

    @triton.jit
    def _probe_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        offs_m = tl.arange(0, M)
        offs_n = tl.arange(0, N)
        offs_k = tl.arange(0, K)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b)  # int8 x int8 -> int32
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

    M = K = N = 16
    a = torch.zeros(M, K, dtype=torch.int8, device=dev)
    b = torch.zeros(K, N, dtype=torch.int8, device=dev)
    c = torch.zeros(M, N, dtype=torch.int32, device=dev)
    _probe_kernel[(1,)](a, b, c, M=M, K=K, N=N)
    torch.cuda.synchronize()
    return True


def _probe_flash_attn(dev: torch.device) -> bool:
    from flash_attn import flash_attn_func
    q = torch.zeros(1, 4, 8, 64, dtype=torch.float16, device=dev)
    k = torch.zeros(1, 4, 8, 64, dtype=torch.float16, device=dev)
    v = torch.zeros(1, 4, 8, 64, dtype=torch.float16, device=dev)
    flash_attn_func(q, k, v, causal=True)
    torch.cuda.synchronize()
    return True


def _probe_sdpa_gqa(dev: torch.device) -> bool:
    q = torch.zeros(1, 4, 8, 64, dtype=torch.float16, device=dev)
    k = torch.zeros(1, 4, 4, 64, dtype=torch.float16, device=dev)  # 2 kv heads
    v = torch.zeros(1, 4, 4, 64, dtype=torch.float16, device=dev)
    torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return True


def _probe_cuda_graphs(dev: torch.device) -> bool:
    g = torch.cuda.CUDAGraph()
    buf = torch.zeros(4, device=dev)
    with torch.cuda.graph(g):
        buf.add_(1)
    g.replay()
    torch.cuda.synchronize()
    return True


@functools.lru_cache(maxsize=None)
def capabilities() -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caps = {
        "device": str(dev),
        "is_cuda": dev.type == "cuda",
        "cc": None,
        "int8": None,       # "triton" | "int_mm"
        "attn": "sdpa",     # "flash" | "sdpa"
        "graphs": False,
        "sdpa_gqa": True,
    }
    if not caps["is_cuda"]:
        return caps

    caps["cc"] = ".".join(str(x) for x in torch.cuda.get_device_capability(dev))
    major, minor = torch.cuda.get_device_capability(dev)
    ampere_plus = (major, minor) >= (8, 0)

    if os.environ.get("YUE_TC_INT8") != "off" and ampere_plus:
        try:
            _probe_triton_int8(dev)
            caps["int8"] = "triton"
        except Exception:
            try:
                a = torch.zeros(32, 16, dtype=torch.int8, device=dev)
                b = torch.zeros(16, 16, dtype=torch.int8, device=dev)
                torch._int_mm(a, b)
                caps["int8"] = "int_mm"
            except Exception:
                caps["int8"] = None

    if os.environ.get("YUE_TC_ATTN") == "sdpa":
        caps["attn"] = "sdpa"
    else:
        try:
            _probe_flash_attn(dev)
            caps["attn"] = "flash"
        except Exception:
            caps["attn"] = "sdpa"

    try:
        caps["sdpa_gqa"] = _probe_sdpa_gqa(dev)
    except Exception:
        caps["sdpa_gqa"] = False

    if not os.environ.get("YUE_TC_NO_GRAPHS"):
        try:
            caps["graphs"] = _probe_cuda_graphs(dev)
        except Exception:
            caps["graphs"] = False
    return caps
