"""A small Llama-style transformer, written from scratch.

Building blocks (each explained in docs/02-model.md):
  - Token embedding: token id -> vector of `dim` numbers
  - RMSNorm: keeps the numbers flowing through the network at a stable scale
  - RoPE: encodes "where in the sequence" a token is by rotating q and k
  - Grouped-query attention (GQA): many query heads share fewer key/value heads,
    which shrinks the KV cache the inference engine has to store
  - SwiGLU feed-forward: the per-token "thinking" layer
  - LM head: vector -> one score (logit) per vocabulary token

Weight names mirror Hugging Face's Llama implementation so real Llama-family
checkpoints can be loaded with a straight name mapping (see forge/weights.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 1027
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 768
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- pieces
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables; `rotate` turns q or k by position.

    Uses the "rotate half" layout (same as Hugging Face Llama), where the
    head dimension is split into two halves that form (x, y) pairs.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [max_seq_len, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, head_dim]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [..., T, n_heads, head_dim]; positions: broadcastable to [..., T]."""
        cos = self.cos[positions].unsqueeze(-2).to(x.dtype)  # [..., T, 1, head_dim]
        sin = self.sin[positions].unsqueeze(-2).to(x.dtype)
        return x * cos + self._rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.dim, bias=False)

    def forward(self, x, positions, rope: RotaryEmbedding):
        cfg = self.cfg
        hd = cfg.head_dim
        *lead, _ = x.shape
        q = self.q_proj(x).view(*lead, cfg.n_heads, hd)
        k = self.k_proj(x).view(*lead, cfg.n_kv_heads, hd)
        v = self.v_proj(x).view(*lead, cfg.n_kv_heads, hd)
        q = rope.rotate(q, positions)
        k = rope.rotate(k, positions)

        # x is [B, T, dim]; every group of query heads shares one K/V head
        rep = cfg.n_heads // cfg.n_kv_heads
        qh = q.transpose(1, 2)  # [B, H, T, hd]
        kh = k.transpose(1, 2).repeat_interleave(rep, dim=1)
        vh = v.transpose(1, 2).repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        out = out.transpose(1, 2)
        return self.o_proj(out.reshape(*lead, cfg.n_heads * hd))


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) )."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, positions, rope):
        x = x + self.self_attn(self.input_layernorm(x), positions, rope)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x
