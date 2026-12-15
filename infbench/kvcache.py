"""Pre-allocated KV cache with pluggable storage formats.

Formats
  fp32 / fp16  plain storage
  fp8          FP8 E4M3 (1 sign, 4 exponent, 3 mantissa bits), direct cast, no scale
  int8         symmetric, one scale per (sequence, head, token)
  int4         symmetric, one scale per (sequence, head, token), two values packed per byte

Scales are per token so the cache stays append-only: adding a token never forces
earlier entries to be re-quantised. Every read goes through the codec, including
the tokens written in the same call, so quality numbers see the real round trip.

Each row keeps its own length. That is what makes speculative rollback (shorten a
row) and continuous batching (reset one row while others keep decoding) cheap.
"""
from __future__ import annotations

import torch

FORMATS = ("fp32", "fp16", "fp8", "int8", "int4")
_FP8_MAX = 448.0  # largest finite E4M3 value


class _Store:
    """One tensor (keys or values) of shape [batch, heads, capacity, head_dim]."""

    def __init__(self, fmt, shape, device, compute_dtype):
        if fmt not in FORMATS:
            raise ValueError(f"unknown KV format {fmt!r}; choose from {FORMATS}")
        B, H, T, D = shape
        self.fmt, self.compute_dtype = fmt, compute_dtype
        self.scale = None
        if fmt == "int4" and D % 2:
            raise ValueError("int4 packing needs an even head_dim")
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "fp8": torch.float8_e4m3fn,
                 "int8": torch.int8, "int4": torch.uint8}[fmt]
        self.data = torch.zeros(B, H, T, D // 2 if fmt == "int4" else D, dtype=dtype, device=device)
        if fmt in ("int8", "int4"):
            self.scale = torch.ones(B, H, T, 1, dtype=torch.float16, device=device)

    def encode(self, x):
        if self.fmt in ("fp32", "fp16"):
            return x.to(self.data.dtype), None
        if self.fmt == "fp8":
            return x.float().clamp(-_FP8_MAX, _FP8_MAX).to(self.data.dtype), None
        qmax = 127 if self.fmt == "int8" else 7
        # Round the scale to fp16 first, so encode and decode use the same number.
        # The floor is the smallest *normal* fp16; a smaller one could flush to zero.
        s = (x.float().abs().amax(-1, keepdim=True) / qmax).clamp(min=6.2e-5).to(torch.float16)
        q = (x.float() / s.float()).round().clamp(-qmax, qmax)
        if self.fmt == "int8":
            return q.to(torch.int8), s
        u = (q + 8).to(torch.uint8)
        return u[..., 0::2] | (u[..., 1::2] << 4), s

    def decode(self, data, scale):
        if self.fmt in ("fp32", "fp16", "fp8"):
            return data.to(self.compute_dtype)
        if self.fmt == "int8":
            return data.to(self.compute_dtype) * scale.to(self.compute_dtype)
        lo = (data & 0xF).to(self.compute_dtype) - 8
        hi = (data >> 4).to(self.compute_dtype) - 8
        return torch.stack((lo, hi), -1).flatten(-2) * scale.to(self.compute_dtype)

    def write(self, x, start, rows=None):
        """Write x [B,H,T,D]. `start` is an int (same for all rows) or a [B] tensor."""
        q, s = self.encode(x)
        T = x.shape[2]
        if isinstance(start, int):
            r = slice(None) if rows is None else rows
            self.data[r, :, start:start + T] = q
            if s is not None:
                self.scale[r, :, start:start + T] = s
        else:
            b = torch.arange(x.shape[0], device=x.device) if rows is None else rows
            b = b[:, None]
            pos = start[:, None] + torch.arange(T, device=x.device)[None]
            self.data[b, :, pos] = q.transpose(1, 2)
            if s is not None:
                self.scale[b, :, pos] = s.transpose(1, 2)

    def read(self, end, rows=None):
        r = slice(None) if rows is None else rows
        return self.decode(self.data[r, :, :end], None if self.scale is None else self.scale[r, :, :end])

    def bytes_per_token(self):
        n = self.data[0, :, 0].numel() * self.data.element_size()
        if self.scale is not None:
            n += self.scale[0, :, 0].numel() * self.scale.element_size()
        return n


class KVCache:
    def __init__(self, cfg, batch, capacity, fmt="fp32", device="cpu", compute_dtype=torch.float32):
        shape = (batch, cfg.n_kv_heads, capacity, cfg.head_dim)
        self.k = [_Store(fmt, shape, device, compute_dtype) for _ in range(cfg.n_layers)]
        self.v = [_Store(fmt, shape, device, compute_dtype) for _ in range(cfg.n_layers)]
        self.fmt, self.capacity, self.batch = fmt, capacity, batch
        self.lens = [0] * batch

    def update(self, layer, k, v, start, end, rows=None):
        self.k[layer].write(k, start, rows)
        self.v[layer].write(v, start, rows)
        return self.k[layer].read(end, rows), self.v[layer].read(end, rows)

    def truncate(self, n, row=None):
        """Roll back to n tokens. Stale entries past n are masked, then overwritten."""
        for r in (range(self.batch) if row is None else [row]):
            if n > self.lens[r]:
                raise ValueError("truncate can only shorten the cache")
            self.lens[r] = n

    def reset_row(self, row):
        self.lens[row] = 0

    def bytes_per_token(self):
        return sum(s.bytes_per_token() for s in self.k + self.v)

    def used_bytes(self):
        return self.bytes_per_token() * sum(self.lens)

    def allocated_bytes(self):
        return self.bytes_per_token() * self.capacity * self.batch
