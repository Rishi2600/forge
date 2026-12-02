"""Turning logits (one score per vocabulary token) into the next token.

  temperature  divide scores before softmax; low = confident/repetitive,
               high = adventurous. 0 means greedy: always take the top score.
  top_k        only keep the k highest-scoring tokens
  top_p        keep the smallest set of tokens whose probabilities add up to p
               ("nucleus sampling")

See docs/04-sampling.md.
"""

from __future__ import annotations

import torch

from .sequence import SamplingParams


def probs_from_logits(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """logits [V] -> probability distribution [V] after temperature/top-k/top-p.

    For temperature 0 this returns a one-hot distribution on the argmax, which
    keeps speculative-decoding math uniform for greedy and sampled requests.
    """
    logits = logits.float()
    if p.temperature <= 0:
        out = torch.zeros_like(logits)
        out[logits.argmax()] = 1.0
        return out
    logits = logits / p.temperature
    if p.top_k and p.top_k < logits.numel():
        kth = torch.topk(logits, p.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if p.top_p < 1.0:
        sorted_p, idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        # drop tokens once the mass *before* them already exceeds top_p
        drop = (cum - sorted_p) > p.top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(0, idx, sorted_p)
        probs = probs / probs.sum()
    return probs


def sample(logits: torch.Tensor, p: SamplingParams, gen: torch.Generator) -> tuple[int, float]:
    """Returns (token_id, log-probability of that token under the raw model)."""
    raw_logprobs = torch.log_softmax(logits.float(), dim=-1)
    if p.temperature <= 0:
        tok = int(logits.argmax())
    else:
        probs = probs_from_logits(logits, p)
        tok = int(torch.multinomial(probs, 1, generator=gen))
    return tok, float(raw_logprobs[tok])
