"""INT8 TensorCore Llama decoder for YuE stage-1, built for the RTX 3080 Ti.

Design (vs. the bitsandbytes path it replaces):
  - every linear (q/k/v fused, o, gate/up fused, down) is one fused Triton
    IMMA kernel: in-kernel per-token quant, INT8 dot, fp16 epilogue;
  - KV cache is static (pre-allocated, [layer, batch, max_len, kv_heads, hd])
    so the whole decode step has fixed shapes and can be captured into a
    CUDA graph (per-step Python overhead ~= 0);
  - classifier-free guidance runs both branches as batch=2 in ONE decode
    step (single GEMMs, single flash call) instead of two unbatched model
    calls per token (HF's UnbatchedClassifierFreeGuidanceLogitsProcessor);
  - attention is flash_attn_with_kvcache with GQA (32/4 heads), RoPE
    applied inside the kernel; prefill uses flash_attn_func (causal).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from yue_tc.kernels import Int8Linear
from yue_tc.backends import capabilities

DECODE_PAD = 32  # decode GEMMs run at M=32 (torch cuBLAS IMMA needs M > 16)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class _Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = getattr(cfg, "hidden_size", 4096)
        nh = getattr(cfg, "num_attention_heads", 32)
        hd = getattr(cfg, "head_dim", None)
        if hd is None:
            hd = h // nh
        kv = getattr(cfg, "num_key_value_heads", 4) * hd
        eps = getattr(cfg, "rms_norm_eps", 1e-5)
        inter = getattr(cfg, "intermediate_size", 11008)
        self.input_norm = RMSNorm(h, eps)
        self.qkv = Int8Linear(h, h + 2 * kv)          # fused q/k/v
        self.o = Int8Linear(h, h)
        self.post_norm = RMSNorm(h, eps)
        self.gate_up = Int8Linear(h, 2 * inter)  # fused gate/up
        self.down = Int8Linear(inter, h)


class Int8LlamaDecoder(nn.Module):
    def __init__(self, cfg, max_len: int = 16384, batch_size: int = 2,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.cfg = cfg
        self.batch_size = batch_size
        self.hidden = getattr(cfg, "hidden_size", 4096)
        self.n_heads = getattr(cfg, "num_attention_heads", 32)
        self.n_kv = getattr(cfg, "num_key_value_heads", 4)
        hd = getattr(cfg, "head_dim", None)
        self.head_dim = hd if hd is not None else self.hidden // self.n_heads
        self.kv_dim = self.n_kv * self.head_dim
        self.max_len = max_len
        n_layers = getattr(cfg, "num_hidden_layers", 32)
        inter = getattr(cfg, "intermediate_size", 11008)
        eps = getattr(cfg, "rms_norm_eps", 1e-5)
        rope_theta = getattr(cfg, "rope_theta", 10000.0)
        vocab = getattr(cfg, "vocab_size", 83968)

        self.embed = nn.Embedding(vocab, self.hidden)
        self.layers = nn.ModuleList(_Layer(cfg) for _ in range(n_layers))
        self.final_norm = RMSNorm(self.hidden, eps)
        self.lm_head = nn.Linear(self.hidden, vocab, bias=False)

        # RoPE (GPT-NeoX half-split, matches flash's rotary_interleaved=False).
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_len, head_dim/2]
        self.register_buffer("cos", freqs.cos().to(dtype))
        self.register_buffer("sin", freqs.sin().to(dtype))

        # Static KV cache: [layer, batch, max_len, kv_heads, head_dim].
        self.register_buffer("k_cache", torch.zeros(
            n_layers, batch_size, max_len, self.n_kv, self.head_dim, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros_like(self.k_cache))
        self.register_buffer("seqlens", torch.zeros(batch_size, dtype=torch.int32))

        self.graph: torch.cuda.CUDAGraph | None = None
        self.token_buf = None
        self.logits_buf = None
        self._attn: str | None = None
        self._sdpa_gqa: bool = True
        self._graphs_ok: bool = True

    # ------------------------------------------------------------------ rope

    def _sdpa_full(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   mask: torch.Tensor | None = None) -> torch.Tensor:
        """Portable full attention (torch SDPA); q/k/v [B, T, H/KV, D]."""
        if self._sdpa_gqa:
            ke, ve = k, v
        else:
            rep = self.n_heads // self.n_kv
            ke = k.repeat_interleave(rep, dim=2)
            ve = v.repeat_interleave(rep, dim=2)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), ke.transpose(1, 2), ve.transpose(1, 2),
            is_causal=mask is None, attn_mask=mask).transpose(1, 2)

    def _sdpa_kvcache(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      li: int) -> torch.Tensor:
        """Portable decode-step attention against the static KV cache."""
        kv_s = self.seqlens
        maxs = int(kv_s.max().item())
        seq = maxs + 1
        B = q.shape[0]
        k_all = self.k_cache[li].new_zeros(B, seq, self.n_kv, self.head_dim)
        v_all = self.v_cache[li].new_zeros(B, seq, self.n_kv, self.head_dim)
        for b in range(B):
            s = int(kv_s[b].item())
            k_all[b, :s].copy_(self.k_cache[li, b, :s])
            v_all[b, :s].copy_(self.v_cache[li, b, :s])
            k_all[b, s] = k[b, 0]
            v_all[b, s] = v[b, 0]
            self.k_cache[li, b, s] = k[b, 0]
            self.v_cache[li, b, s] = v[b, 0]
        ar = torch.arange(seq, device=q.device)
        mask = torch.where(ar[None, :] > kv_s[:, None],
                           torch.full((1, 1), float("-inf"), device=q.device, dtype=torch.float16),
                           torch.zeros(1, 1, device=q.device, dtype=torch.float16))
        return self._sdpa_full(q, k_all, v_all, mask.unsqueeze(1).unsqueeze(1))  # [B,1,1,seq]

    def _attn_init(self, dev):
        caps = capabilities()
        self._attn = caps["attn"]
        self._sdpa_gqa = caps["sdpa_gqa"]
        self._graphs_ok = caps["graphs"]

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x: [B, T, H, D], pos: [T] -> rotated x."""
        cos = self.cos[pos].unsqueeze(0).unsqueeze(2)  # [1, T, 1, D/2]
        sin = self.sin[pos].unsqueeze(0).unsqueeze(2)
        x1, x2 = x[..., : self.head_dim // 2], x[..., self.head_dim // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def _rope_decode(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Per-batch-element rotation for decode: x [B, 1, H, D], pos [B]."""
        cos = self.cos[pos].unsqueeze(1).unsqueeze(1)  # [B, 1, 1, D/2]
        sin = self.sin[pos].unsqueeze(1).unsqueeze(1)
        x1, x2 = x[..., : self.head_dim // 2], x[..., self.head_dim // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    # --------------------------------------------------------------- prefill

    @torch.inference_mode()
    def _forward_cond(self, x: torch.Tensor, fill_cache: bool, cache_off: int):
        """One forward over [1, T, hidden]. flash_attn_func (causal).
        Returns logits at the last position."""
        T = x.shape[1]
        if self._attn is None:
            self._attn_init(x.device)
        pos = torch.arange(T, device=x.device)
        for li, layer in enumerate(self.layers):
            h_in = layer.input_norm(x).reshape(-1, self.hidden)
            qkv = layer.qkv(h_in)  # [1*T, h + 2kv]
            q = qkv[:, : self.hidden].view(1, T, self.n_heads, self.head_dim)
            k = qkv[:, self.hidden : self.hidden + self.kv_dim].view(1, T, self.n_kv, self.head_dim)
            v = qkv[:, self.hidden + self.kv_dim :].view(1, T, self.n_kv, self.head_dim)
            q = self._rope(q, pos)
            k = self._rope(k, pos)
            if self._attn == "flash":
                from flash_attn import flash_attn_func
                o = flash_attn_func(q, k, v, causal=True)  # [1, T, H, D]
            else:
                o = self._sdpa_full(q, k, v)  # causal (same q/k length)
            o = o.reshape(-1, self.hidden)
            x = x + layer.o(o).reshape(1, T, self.hidden)
            h2 = layer.post_norm(x)
            gu = layer.gate_up(h2.reshape(-1, self.hidden)).reshape(1, T, layer.gate_up.out_features)
            g, u = gu.chunk(2, dim=-1)
            x = x + layer.down((F.silu(g) * u).reshape(-1, layer.down.in_features)).reshape(1, T, self.hidden)
            if fill_cache:
                self.k_cache[li, cache_off, :T].copy_(k.squeeze(0))
                self.v_cache[li, cache_off, :T].copy_(v.squeeze(0))
        h = self.final_norm(x)[:, -1:]
        return self.lm_head(h)[0]  # [vocab]

    def prefill(self, history: torch.Tensor) -> torch.Tensor:
        """history: [1, L] -> logits [2, vocab] at the last position.

        Branch 0 = full history (conditional); branch 1 = its last token
        (unconditional, matches HF's guidance semantics). KV is written to
        the static cache; seqlens = [L, 1].
        """
        L = history.shape[1]
        x0 = self.embed(history)
        cond_logits = self._forward_cond(x0, fill_cache=True, cache_off=0)
        x1 = self.embed(history[:, -1:])
        uncond_logits = self._forward_cond(x1, fill_cache=True, cache_off=1)
        self.seqlens.copy_(torch.tensor([L, 1], dtype=torch.int32, device=x0.device))
        return torch.stack([cond_logits, uncond_logits])  # [2, vocab]

    @torch.inference_mode()
    def prefill_batch(self, input_ids: torch.Tensor) -> None:
        """Plain prefill (no CFG branch): input_ids [B, L] -> cache filled,
        seqlens = [L] * B. Used by stage 2 (batch refinement)."""
        B, L = input_ids.shape
        if self._attn is None:
            self._attn_init(input_ids.device)
        pos = torch.arange(L, device=input_ids.device)
        x = self.embed(input_ids)
        for li, layer in enumerate(self.layers):
            h_in = layer.input_norm(x).reshape(-1, self.hidden)
            qkv = layer.qkv(h_in)
            q = qkv[:, : self.hidden].view(B, L, self.n_heads, self.head_dim)
            k = qkv[:, self.hidden : self.hidden + self.kv_dim].view(B, L, self.n_kv, self.head_dim)
            v = qkv[:, self.hidden + self.kv_dim :].view(B, L, self.n_kv, self.head_dim)
            q = self._rope(q, pos)
            k = self._rope(k, pos)
            if self._attn == "flash":
                from flash_attn import flash_attn_func
                o = flash_attn_func(q, k, v, causal=True)  # [B, L, H, D]
            else:
                o = self._sdpa_full(q, k, v)
            o = o.reshape(-1, self.hidden)
            x = x + layer.o(o).reshape(B, L, self.hidden)
            h2 = layer.post_norm(x)
            gu = layer.gate_up(h2.reshape(-1, self.hidden)).reshape(B, L, layer.gate_up.out_features)
            g, u = gu.chunk(2, dim=-1)
            x = x + layer.down((F.silu(g) * u).reshape(-1, layer.down.in_features)).reshape(B, L, self.hidden)
            self.k_cache[li, :, :L].copy_(k)
            self.v_cache[li, :, :L].copy_(v)
        self.seqlens.fill_(L)

    # ------------------------------------------------------------ decode step

    @torch.inference_mode()
    def decode_step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """One batched decode step. token_ids: [B] (all rows share the same
        next token). Returns logits [B, vocab]. Writes KV at seqlens."""
        B = self.batch_size
        if self._attn is None:
            self._attn_init(token_ids.device)
        x = self.embed(token_ids)  # [B, hidden]
        if x.shape[0] < DECODE_PAD:
            x = torch.cat([x, x.new_zeros(DECODE_PAD - x.shape[0], self.hidden)])
        kv_s = self.seqlens
        for li, layer in enumerate(self.layers):
            h_in = layer.input_norm(x)
            qkv = layer.qkv(h_in)[:B].contiguous()
            q = qkv[:, : self.hidden].view(B, 1, self.n_heads, self.head_dim)
            k = qkv[:, self.hidden : self.hidden + self.kv_dim].view(B, 1, self.n_kv, self.head_dim)
            v = qkv[:, self.hidden + self.kv_dim :].view(B, 1, self.n_kv, self.head_dim)
            # NOTE: rotary is applied here (verified vs HF) instead of inside
            # flash_attn_with_kvcache, whose rotary path is broken in the
            # sm_86 build (writes garbage keys; no-rotary path is exact).
            q = self._rope_decode(q, kv_s)
            k = self._rope_decode(k, kv_s)
            if self._attn == "flash":
                from flash_attn import flash_attn_with_kvcache
                o = flash_attn_with_kvcache(
                    q, self.k_cache[li], self.v_cache[li],
                    cache_seqlens=kv_s, k=k, v=v, causal=True)
            else:
                o = self._sdpa_kvcache(q, k, v, li)
            o = o.view(B, self.hidden)
            if o.shape[0] < DECODE_PAD:
                o = torch.cat([o, o.new_zeros(DECODE_PAD - B, self.hidden)])
            x = x + layer.o(o)
            h2 = layer.post_norm(x)
            gu = layer.gate_up(h2)
            g, u = gu.chunk(2, dim=-1)
            x = x + layer.down(F.silu(g) * u)
        self.seqlens.add_(1)
        return self.lm_head(self.final_norm(x)[: self.batch_size])  # [B, vocab]

    # ------------------------------------------------------------ cuda graph

    def warmup_decode(self, n: int = 3):
        tok = torch.zeros(self.batch_size, dtype=torch.int64, device=self.k_cache.device)
        for _ in range(n):
            self.decode_step(tok)

    def capture_graph(self):
        if not getattr(self, "_graphs_ok", True):
            return None
        self.token_buf = torch.zeros(self.batch_size, dtype=torch.int64, device=self.k_cache.device)
        self.logits_buf = torch.empty(self.batch_size, self.cfg.vocab_size, dtype=torch.float16,
                                      device=self.k_cache.device)
        try:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits_buf.copy_(self.decode_step(self.token_buf))
        except Exception:
            self.graph = None
            self._graphs_ok = False
        return self.graph

    def replay_step(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.token_buf.copy_(token_ids)
        self.graph.replay()
        return self.logits_buf

    def reset(self):
        self.seqlens.zero_()
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.graph = None

    # ------------------------------------------------------------------- load

    @classmethod
    def from_ckpt(cls, ckpt_path: str, max_len: int = 16384, batch_size: int = 2,
                  device: str = "cuda") -> "Int8LlamaDecoder":
        """Load an INT8 checkpoint (convert.py output) plus the model config.

        The config JSON must sit next to the checkpoint (config.json).
        Weights land on CPU first, then the caller moves the decoder to
        the GPU (avoids a 6GB VRAM peak during load).
        """
        from dataclasses import dataclass
        import json
        import os

        from safetensors.torch import load_file

        cfg_dir = os.path.dirname(os.path.abspath(ckpt_path))
        with open(os.path.join(cfg_dir, "config.json")) as f:
            raw = json.load(f)

        @dataclass
        class Cfg:
            vocab_size: int = raw.get("vocab_size", 83968)
            hidden_size: int = raw.get("hidden_size", 4096)
            num_hidden_layers: int = raw.get("num_hidden_layers", 32)
            num_attention_heads: int = raw.get("num_attention_heads", 32)
            num_key_value_heads: int = raw.get("num_key_value_heads", 4)
            head_dim: int = raw.get("head_dim") or raw.get("hidden_size", 4096) // raw.get("num_attention_heads", 32)
            intermediate_size: int = raw.get("intermediate_size", 11008)
            rms_norm_eps: float = raw.get("rms_norm_eps", 1e-5)
            rope_theta: float = raw.get("rope_theta", 10000.0)
            max_position_embeddings: int = raw.get("max_position_embeddings", 16384)

        decoder = cls(Cfg(), max_len=max_len, batch_size=batch_size)
        state = load_file(ckpt_path)
        missing = decoder.load_state_dict(state, strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"unexpected keys in checkpoint: {missing.unexpected_keys[:5]}")
        return decoder
