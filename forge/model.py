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

The attention layer has two modes:
  - training / reference mode: plain causal attention over the full sequence
  - engine mode: the inference engine passes an `AttnContext` and attention
    reads/writes the paged KV cache instead (see forge/engine/attention.py)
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
    dropout: float = 0.0  # training only; inference runs in eval mode (no dropout)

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

    def forward(self, x, positions, rope: RotaryEmbedding, ctx=None):
        cfg = self.cfg
        hd = cfg.head_dim
        *lead, _ = x.shape
        q = self.q_proj(x).view(*lead, cfg.n_heads, hd)
        k = self.k_proj(x).view(*lead, cfg.n_kv_heads, hd)
        v = self.v_proj(x).view(*lead, cfg.n_kv_heads, hd)
        q = rope.rotate(q, positions)
        k = rope.rotate(k, positions)

        if ctx is not None:
            # Engine mode: x is a flat batch [T, dim] of tokens from many
            # sequences; the paged-attention kernel handles cache + masking.
            out = ctx.attend(self.layer_idx, q, k, v)  # [T, n_heads, hd]
        else:
            # Training / reference mode: x is [B, T, dim].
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
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, positions, rope, ctx=None):
        x = x + self.drop(self.self_attn(self.input_layernorm(x), positions, rope, ctx))
        x = x + self.drop(self.mlp(self.post_attention_layernorm(x)))
        return x


# ----------------------------------------------------------------------- model
class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.apply(self._init_weights)
        # GPT-2 style: scale down residual output projections by depth
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def forward(self, tokens, positions=None, ctx=None, targets=None, logits_idx=None):
        """
        Training/reference: tokens [B, T]  -> logits [B, T, V] (and loss if targets)
        Engine mode:        tokens [T] flat, positions [T], ctx=AttnContext
                            -> logits for rows `logits_idx` only (saves compute)
        """
        if positions is None:
            positions = torch.arange(tokens.shape[-1], device=tokens.device)
        x = self.embed_drop(self.embed_tokens(tokens))
        for layer in self.layers:
            x = layer(x, positions, self.rope, ctx)
        x = self.norm(x)
        if logits_idx is not None:
            x = x[logits_idx]
        logits = self.lm_head(x)
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            return logits, loss
        return logits

    @torch.no_grad()
    def generate_naive(self, ids: list[int], max_new_tokens: int, eos_id: int | None = None):
        """Greedy decoding that recomputes the WHOLE sequence for every new token.

        This is the "no KV cache" baseline: correct but wasteful. The engine's
        output is tested against this, and the benchmark compares the two.
        """
        out = list(ids)
        for _ in range(max_new_tokens):
            x = torch.tensor([out[-self.cfg.max_seq_len :]])
            logits = self(x)[0, -1]
            nxt = int(logits.argmax())
            out.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
        return out[len(ids) :]
