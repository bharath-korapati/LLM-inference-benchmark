"""Minimal Llama / Qwen2 style decoder that shares its weight names with Hugging Face.

One engine runs both the small model trained in this repo and real open-weight
checkpoints (Qwen2, Qwen2.5, Llama-architecture models without RoPE scaling).
"""
from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kvcache import KVCache


@dataclass
class Config:
    vocab_size: int = 65
    dim: int = 320
    n_layers: int = 6
    n_heads: int = 5
    n_kv_heads: int = 5
    ffn_dim: int = 864
    head_dim: int = 64
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qkv_bias: bool = False
    tie_embeddings: bool = False
    max_len: int = 512


_NVTX = False


def enable_nvtx(on=True):
    """Emit NVTX ranges so an Nsight Systems trace can be split by phase and module."""
    global _NVTX
    _NVTX = on and torch.cuda.is_available()


def span(name):
    return torch.cuda.nvtx.range(name) if _NVTX else contextlib.nullcontext()


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.dim, c.n_heads * c.head_dim, bias=c.qkv_bias)
        self.k_proj = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=c.qkv_bias)
        self.v_proj = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=c.qkv_bias)
        self.o_proj = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)

    def forward(self, x, cos, sin, mask, causal, cache, layer, start, end, rows):
        B, T, _ = x.shape
        c = self.c
        q = self.q_proj(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            with span("kv_cache"):
                k, v = cache.update(layer, k, v, start, end, rows)
        if c.n_kv_heads != c.n_heads:
            r = c.n_heads // c.n_kv_heads
            k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.up_proj = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.down_proj = nn.Linear(c.ffn_dim, c.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c.dim, c.norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.dim, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, *a):
        with span("attention"):
            x = x + self.self_attn(self.input_layernorm(x), *a)
        with span("mlp"):
            return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim, c.norm_eps)


class LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._rope = None

    @property
    def device(self):
        return self.lm_head.weight.device

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def _tables(self, n):
        key = (self.device, self.dtype)
        if self._rope is None or self._rope[0] != key or self._rope[1].shape[0] < n:
            d = self.cfg.head_dim
            n = max(n, self.cfg.max_len)
            inv = 1.0 / self.cfg.rope_theta ** (torch.arange(0, d, 2, device=self.device).float() / d)
            t = torch.outer(torch.arange(n, device=self.device).float(), inv)
            t = torch.cat((t, t), -1)
            self._rope = (key, t.cos().to(self.dtype), t.sin().to(self.dtype))
        return self._rope[1], self._rope[2]

    def new_cache(self, batch=1, capacity=None, fmt="fp32"):
        return KVCache(self.cfg, batch, capacity or self.cfg.max_len, fmt, self.device, self.dtype)

    def forward(self, ids, cache=None, rows=None, lengths=None, last_only=False):
        """ids [B,T]. With a cache, tokens are appended after each row's current length.

        rows     which cache rows these sequences live in (default: all, in order)
        lengths  real token count per row when ids is right-padded
        """
        B, T = ids.shape
        start, end, mask, causal = 0, T, None, T > 1
        if cache is None:
            cos, sin = (t[:T][None, None] for t in self._tables(T))
        else:
            rowlist = list(range(cache.batch)) if rows is None else list(rows)
            if len(rowlist) != B:
                raise ValueError("batch does not match cache rows")
            past = [cache.lens[r] for r in rowlist]
            end = max(past) + T
            if end > cache.capacity:
                raise ValueError(f"KV cache overflow: need {end}, capacity {cache.capacity}")
            C, S = self._tables(end)
            if min(past) == max(past):
                start = past[0]
                cos, sin = C[start:end][None, None], S[start:end][None, None]
                causal = T > 1 and start == 0
                if T > 1 and start > 0:
                    mask = torch.ones(T, end, dtype=torch.bool, device=ids.device).tril(start)[None, None]
            else:
                start = torch.tensor(past, device=ids.device)
                pos = start[:, None] + torch.arange(T, device=ids.device)[None]
                cos, sin = C[pos][:, None], S[pos][:, None]
                causal = False
                mask = (torch.arange(end, device=ids.device)[None, None] <= pos[:, :, None])[:, None]
            rows = None if rows is None else torch.tensor(rowlist, device=ids.device)
        x = self.model.embed_tokens(ids)
        for i, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, mask, causal, cache, i, start, end, rows)
        if cache is not None:
            for j, r in enumerate(rowlist):
                cache.lens[r] = past[j] + (T if lengths is None else lengths[j])
        if last_only:
            if lengths is None:
                x = x[:, -1:]
            else:
                idx = torch.tensor(lengths, device=x.device) - 1
                x = x[torch.arange(B, device=x.device), idx][:, None]
        return self.lm_head(self.model.norm(x))

    def weight_bytes(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def save(self, path):
        sd = {k: v.detach().cpu().to(torch.float16) for k, v in self.state_dict().items()}
        torch.save({"config": asdict(self.cfg), "state": sd}, path)

    @staticmethod
    def load(path, device="cpu", dtype=torch.float32):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = LM(Config(**blob["config"]))
        m.load_state_dict(blob["state"])
        return m.to(device=device, dtype=dtype).eval()


def config_from_hf(d):
    kind = d.get("model_type")
    if kind not in ("llama", "qwen2"):
        raise ValueError(f"unsupported architecture {kind!r}; this engine runs llama and qwen2 checkpoints")
    rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("RoPE scaling is not implemented, so this checkpoint would give wrong output")
    if kind == "llama" and (d.get("attention_bias") or d.get("mlp_bias")):
        raise ValueError("Llama checkpoints with bias terms are not supported")
    if d.get("use_sliding_window"):
        raise ValueError("sliding-window attention is not supported")
    if d.get("hidden_act", "silu") != "silu":
        raise ValueError(f"unsupported activation {d['hidden_act']!r}")
    h = d["num_attention_heads"]
    return Config(
        vocab_size=d["vocab_size"], dim=d["hidden_size"], n_layers=d["num_hidden_layers"], n_heads=h,
        n_kv_heads=d.get("num_key_value_heads") or h, ffn_dim=d["intermediate_size"],
        head_dim=d.get("head_dim") or d["hidden_size"] // h,
        rope_theta=float(rope.get("rope_theta") or d.get("rope_theta") or 10000.0),
        norm_eps=d.get("rms_norm_eps", 1e-6), qkv_bias=kind == "qwen2",
        tie_embeddings=d.get("tie_word_embeddings", False),
        max_len=min(d.get("max_position_embeddings", 4096), 4096))


def load_hf(name_or_path, device="cuda", dtype=torch.float16):
    """Load an open-weight checkpoint from a local folder or the Hugging Face Hub."""
    from safetensors.torch import load_file
    path = Path(name_or_path)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    cfg = config_from_hf(json.loads((path / "config.json").read_text(encoding="utf-8")))
    sd = {}
    for f in sorted(path.glob("*.safetensors")):
        sd.update(load_file(str(f)))
    if not sd:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    if cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    with torch.device("meta"):
        m = LM(cfg)
    sd = {k: v.to(dtype) for k, v in sd.items() if not k.endswith("rotary_emb.inv_freq")}
    m.load_state_dict(sd, strict=True, assign=True)
    if cfg.tie_embeddings:
        m.lm_head.weight = m.model.embed_tokens.weight
    return m.to(device).eval()
