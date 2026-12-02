"""Speculative decoding must never change WHAT the main model would say.

Greedy: the output must match the main model's greedy output token for token,
whatever the draft model guesses.
Sampled: the output distribution must match the main model's distribution.
We check that exactly on a tiny 12-token vocabulary by comparing the observed
frequency of every (token1, token2) pair against the true probabilities.
"""

import pytest
import torch

from forge.engine import EngineConfig, LLMEngine, SamplingParams
from tests.conftest import FakeTokenizer, make_model
from tests.test_engine import naive, prompts


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("same_draft", [False, True])
def test_spec_greedy_matches_target(k, same_draft):
    target = make_model(seed=0)
    draft = target if same_draft else make_model(dim=16, layers=1, heads=2, kv_heads=1, ffn=32, seed=42)
    eng = LLMEngine(target, FakeTokenizer(64), EngineConfig(num_blocks=80, block_size=4, spec_k=k), draft_model=draft)
    ps = prompts(6, seed=11)
    sp = SamplingParams(max_tokens=30, temperature=0.0, ignore_eos=True)
    seqs = eng.generate(ps, sp)
    for p, s in zip(ps, seqs):
        assert s.output_ids == naive(target, p, 30)
    if same_draft:
        assert eng.spec_accept_rate() == 1.0
    assert eng.bm.num_used == 0


def test_spec_with_tight_memory_and_preemption():
    target = make_model(seed=0)
    draft = make_model(dim=16, layers=1, heads=2, kv_heads=1, ffn=32, seed=3)
    eng = LLMEngine(target, FakeTokenizer(64), EngineConfig(num_blocks=16, block_size=4, spec_k=4,
                                                            max_batched_tokens=40), draft_model=draft)
    ps = prompts(8, seed=12, hi=20)
    sp = SamplingParams(max_tokens=20, temperature=0.0, ignore_eos=True)
    seqs = eng.generate(ps, sp)
    for p, s in zip(ps, seqs):
        assert s.output_ids == naive(target, p, 20)


@torch.no_grad()
def exact_pair_probs(model, prompt):
    """True P(t1, t2 | prompt) for a tiny-vocab model at temperature 1."""
    V = model.cfg.vocab_size
    p1 = torch.softmax(model(torch.tensor([prompt]))[0, -1].float(), -1)
    batch = torch.tensor([prompt + [t] for t in range(V)])
    p2 = torch.softmax(model(batch)[:, -1].float(), -1)  # [V, V]
    return p1[:, None] * p2


def test_spec_sampling_preserves_distribution():
    V = 12
    target = make_model(vocab=V, seed=5)
    draft = make_model(vocab=V, dim=16, layers=1, heads=2, kv_heads=1, ffn=32, seed=99)
    with torch.no_grad():  # soften both models so many pairs have real probability
        for m in (target, draft):
            m.lm_head.weight.mul_(0.25)
    prompt = [1, 2, 3]
    true = exact_pair_probs(target, prompt)

    n = 6000
    eng = LLMEngine(target, FakeTokenizer(V), EngineConfig(num_blocks=4000, block_size=4, spec_k=2,
                                                           max_num_seqs=256, max_batched_tokens=1024,
                                                           enable_prefix_caching=False), draft_model=draft)
    sps = [SamplingParams(max_tokens=2, temperature=1.0, seed=i, ignore_eos=True) for i in range(n)]
    seqs = eng.generate([prompt] * n, sps)
    counts = torch.zeros(V, V)
    for s in seqs:
        a, b = s.output_ids[:2]
        counts[a, b] += 1
    emp = counts / n
    tv = 0.5 * (emp - true).abs().sum().item()
    assert eng.spec_proposed > 0
    # with 6000 samples over 144 cells, sampling noise alone gives TV around 0.04-0.06
    assert tv < 0.08, f"total variation {tv:.3f} too large"
