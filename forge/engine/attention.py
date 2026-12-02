"""Paged attention: attention that reads keys/values from scattered KV blocks.

The KV cache is one big pool of slots per layer:
    k_cache[layer]: [num_blocks * block_size, n_kv_heads, head_dim]
A token at position `pos` of a sequence lives in slot
    block_table[pos // block_size] * block_size + pos % block_size

Each engine step feeds the model a *flat* batch: the new tokens of every
scheduled sequence glued together ([T, dim]). Inside every attention layer:
  1. write the new tokens' K and V into their slots   (slot_mapping)
  2. for each sequence, gather all of its K/V slots   (block tables)
  3. run causal attention for that sequence's new queries

Sequences that only feed one token (plain decoding) are batched into a single
padded attention call; sequences feeding many tokens (prefill chunks, or
speculative verification) are run one by one.

See docs/05-paged-attention.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..model import ModelConfig


class KVCache:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype=torch.float32):
        self.num_blocks = num_blocks
        self.block_size = block_size
        n_slots = num_blocks * block_size
        shape = (n_slots, cfg.n_kv_heads, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype) for _ in range(cfg.n_layers)]

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


@dataclass
class SeqSlice:
    start: int  # offset of this sequence's new tokens in the flat batch
    n: int  # number of new tokens
    ctx_len: int  # tokens in context AFTER this step (cached + new)
    slots: torch.Tensor  # [ctx_len] cache slots for positions 0..ctx_len-1


def slots_for(block_table: list[int], block_size: int, start: int, end: int) -> torch.Tensor:
    pos = torch.arange(start, end)
    bt = torch.tensor(block_table, dtype=torch.long)
    return bt[pos // block_size] * block_size + pos % block_size


class AttnContext:
    """Everything one forward pass needs to use the paged KV cache."""

    def __init__(self, cache: KVCache, slices: list[SeqSlice], slot_mapping: torch.Tensor):
        self.cache = cache
        self.slices = slices
        self.slot_mapping = slot_mapping  # [T] where each new token's K/V goes
        self.single = [s for s in slices if s.n == 1]
        self.multi = [s for s in slices if s.n > 1]
        if self.single:
            # Pre-build the padded gather index + mask for the decode group once;
            # every layer reuses it.
            max_ctx = max(s.ctx_len for s in self.single)
            idx = torch.zeros(len(self.single), max_ctx, dtype=torch.long)
            mask = torch.zeros(len(self.single), 1, 1, max_ctx, dtype=torch.bool)
            for i, s in enumerate(self.single):
                idx[i, : s.ctx_len] = s.slots
                mask[i, 0, 0, : s.ctx_len] = True
            self.dec_rows = torch.tensor([s.start for s in self.single])
            self.dec_idx = idx
            self.dec_mask = mask
        self.multi_masks = []
        for s in self.multi:
            # query i sits at position ctx_len - n + i and may see keys 0..that position
            q_pos = torch.arange(s.ctx_len - s.n, s.ctx_len).unsqueeze(1)
            k_pos = torch.arange(s.ctx_len).unsqueeze(0)
            self.multi_masks.append(k_pos <= q_pos)

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q: [T, H, D]  k, v: [T, KVH, D]  ->  [T, H, D]"""
        kc, vc = self.cache.k[layer], self.cache.v[layer]
        kc.index_copy_(0, self.slot_mapping, k.to(kc.dtype))
        vc.index_copy_(0, self.slot_mapping, v.to(vc.dtype))
        out = torch.empty_like(q)

        if self.single:
            qd = q[self.dec_rows].unsqueeze(2)  # [B, H, 1, D]
            kd = kc[self.dec_idx].transpose(1, 2).to(q.dtype)  # [B, KVH, L, D]
            vd = vc[self.dec_idx].transpose(1, 2).to(q.dtype)
            o = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=self.dec_mask, enable_gqa=True)
            out[self.dec_rows] = o.squeeze(2)

        for s, mask in zip(self.multi, self.multi_masks):
            qs = q[s.start : s.start + s.n].transpose(0, 1).unsqueeze(0)  # [1, H, n, D]
            ks = kc[s.slots].transpose(0, 1).unsqueeze(0).to(q.dtype)  # [1, KVH, L, D]
            vs = vc[s.slots].transpose(0, 1).unsqueeze(0).to(q.dtype)
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, enable_gqa=True)
            out[s.start : s.start + s.n] = o[0].transpose(0, 1)
        return out
