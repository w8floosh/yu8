"""INT8 linear on NVIDIA TensorCores (sm_86 / RTX 3080 Ti).

Uses torch._int_mm / torch._scaled_mm, which dispatch to cuBLAS IMMA
(INT8 tensor-core) kernels, 2x the dense FP16 rate on GA102.

vs. bitsandbytes Linear8bitLt (the slow path in YuE):
  - one cuBLAS call + a few elementwise ops per forward, no per-matmul
    Python quant-state logic, no separate quantize/dequantize kernels;
  - the activation quantization and output scaling are plain tensor ops,
    so the per-token CPU dispatch cost collapses.

Quantization (symmetric, both operands):
  - weights: per-output-channel scale, computed once at conversion time;
  - activations: per-token scale, computed on the fly.
  Accumulation stays fp32 (int32 inside the kernel), dequantized to fp16.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["Int8TensorCoreLinear", "quantize_weight"]


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization of a [N, K] weight."""
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 127.0
    w_int8 = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return w_int8, scale.squeeze(1)


class Int8TensorCoreLinear(nn.Module):
    __constants__ = ["in_features", "out_features"]

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        assert in_features % 16 == 0 and out_features % 16 == 0, "IMMA requires K,N % 16 == 0"
        self.register_buffer("w_int8", torch.empty(in_features, out_features, dtype=torch.int8))
        self.register_buffer("w_scale", torch.empty(out_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def set_weight(self, w: torch.Tensor, bias: torch.Tensor | None = None):
        w_int8, w_scale = quantize_weight(w)  # on [N, K]; scale is per output column
        self.w_int8.copy_(w_int8.t().contiguous())  # torch._int_mm needs [K, N]
        self.w_scale.copy_(w_scale)
        if bias is not None:
            self.bias.copy_(bias)

    def _quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [M, K] fp16 -> (a_int8 [M, K], a_scale [M, 1]) symmetric per-token."""
        xf = x.float()
        a_scale = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
        a_int8 = torch.round(xf / a_scale).clamp(-127, 127).to(torch.int8)
        return a_int8, a_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [M, K] fp16 -> [M, N] fp16.

        torch._int_mm requires M > 16 (cuBLAS IMMA guard), so decode steps
        (M=1) are zero-padded to 32 rows and sliced back. The padding costs
        compute only; the per-step wall time is set by reading the 6.2GB of
        int8 weights from VRAM once, which M=32 still does exactly once.
        """
        x = x.contiguous()
        orig_m = x.shape[0]
        if orig_m < 32:
            pad = x.new_zeros(32 - orig_m, x.shape[1])
            x = torch.cat([x, pad], dim=0)
        a_int8, a_scale = self._quantize_input(x)
        acc = torch._int_mm(a_int8, self.w_int8)  # [M, N] int32
        out = (acc.float() * (a_scale * self.w_scale.unsqueeze(0))).half()
        if orig_m < 32:
            out = out[:orig_m]
        if self.bias is not None:
            out = out + self.bias
        return out
