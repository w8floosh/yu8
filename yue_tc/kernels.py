"""INT8 linear on Ampere tensor cores, fully fused in Triton.

One kernel launch does: per-token activation quantization (pass 1), the
INT8 x INT8 -> INT32 dot (pass 2, mma.m16n8k32 IMMA on sm_86), and the
scale/bias fp16 epilogue. No intermediate tensors, no torch-side quant,
no extra kernels -- this is what keeps the per-step CPU dispatch tiny.

Weights are pre-quantized to [K, N] int8 with per-output-column fp16
scales (see convert.py). The same kernel serves every linear in the
decoder, including the fused q/k/v and gate/up projections (concatenated
along N).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl

from yue_tc.backends import capabilities

__all__ = ["Int8Linear", "quantize_weight"]


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w: [N, K] fp16 -> (w_int8 [K, N] contiguous, w_scale [N] fp16)."""
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 127.0).to(torch.float16)
    w_int8 = torch.round(w.float() / scale.float()).clamp(-127, 127).to(torch.int8)
    return w_int8.t().contiguous(), scale.squeeze(1)


@triton.jit
def _int8_linear_kernel(
    x_ptr, w_ptr, o_ptr, w_scale_ptr, bias_ptr,
    M, K, N,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    xm = offs_m[:, None] < M

    # Pass 1: per-row activation absmax (symmetric per-token scale).
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    row_max = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=xm, other=0.0)
        row_max = tl.maximum(row_max, tl.max(tl.abs(x), axis=1))
        x_ptrs += BLOCK_K * stride_xk
    a_scale = row_max / 127.0
    a_scale = tl.where(a_scale < 1e-12, 1.0, a_scale)  # zero rows stay zero

    # Pass 2: quantize (round-half-away-from-zero) and IMMA dot over K.
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=xm, other=0.0)
        scaled = x / a_scale[:, None]
        a = tl.where(scaled >= 0, scaled + 0.5, scaled - 0.5).to(tl.int8)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)  # int8 x int8 -> int32 (mma.m16n8k32)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    w_scale = tl.load(w_scale_ptr + offs_n)
    out = acc.to(tl.float32) * (a_scale[:, None] * w_scale[None, :])
    if HAS_BIAS:
        out = out + tl.load(bias_ptr + offs_n)
    o_ptrs = o_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, out.to(tl.float16), mask=xm)


class Int8Linear(nn.Module):
    """Fused TensorCore INT8 linear (weights [K, N] int8 + per-column scale).

    Backend is chosen lazily at the first forward (device is known then):
      - "triton": fused IMMA kernel (Ampere+);
      - "int_mm": torch._int_mm fallback (Ampere+, no Triton);
      - "fp16":   dequantized weights, plain matmul (any device).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        assert in_features % 16 == 0 and out_features % 16 == 0, "IMMA needs K, N % 16 == 0"
        self.register_buffer("w_int8", torch.empty(in_features, out_features, dtype=torch.int8))
        self.register_buffer("w_scale", torch.ones(out_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.backend: str | None = None

    @torch.no_grad()
    def _make_fp16(self):
        """Reconstruct fp16 weights from the INT8 form (lossy but portable)."""
        self.register_buffer("w_fp16", (self.w_int8.float() * self.w_scale.unsqueeze(0)).half(),
                             persistent=False)
        del self._buffers["w_int8"]
        del self._buffers["w_scale"]

    @torch.no_grad()
    def set_weight(self, w: torch.Tensor, bias: torch.Tensor | None = None):
        w_int8, w_scale = quantize_weight(w)
        self.w_int8.copy_(w_int8)
        self.w_scale.copy_(w_scale)
        if bias is not None:
            self.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend is None:
            self.backend = capabilities()["int8"] or "fp16"
            if self.backend == "fp16":
                self._make_fp16()
        if self.backend == "fp16":
            out = x.half() @ self.w_fp16
            if self.bias is not None:
                out = out + self.bias
            return out
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        if self.backend == "int_mm":
            a_scale = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
            a_int8 = torch.round(x.float() / a_scale).clamp(-127, 127).to(torch.int8)
            if M <= 16:
                pad = a_int8.new_zeros(32 - M, K)
                a_int8 = torch.cat([a_int8, pad], dim=0)
            acc = torch._int_mm(a_int8, self.w_int8)
            out = (acc.float() * (a_scale * self.w_scale.unsqueeze(0))).half()[:M]
            if self.bias is not None:
                out = out + self.bias
            return out
        out = torch.empty(M, N, dtype=torch.float16, device=x.device)
        BLOCK_M = 128 if M > 32 else 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, 128))
        _int8_linear_kernel[grid](
            x, self.w_int8, out, self.w_scale, self.bias,
            M, K, N,
            x.stride(0), x.stride(1),
            self.w_int8.stride(0), self.w_int8.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=128, BLOCK_K=64,
            HAS_BIAS=self.bias is not None,
        )
        return out
