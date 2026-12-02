"""The engine must produce exactly what the naive (no-cache) model produces.

Each config stresses a different mechanism: plenty of memory, memory so tight
that requests get preempted, a tiny token budget that forces chunked prefill,
shared prompt prefixes for prefix caching, and odd block sizes.
"""

import random

import pytest
import torch

from forge.engine import EngineConfig, LLMEngine, SamplingParams
from tests.conftest import FakeTokenizer, make_model


def prompts(n, seed=0, vocab=63, lo=3, hi=60):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(rng.randint(lo, hi))] for _ in range(n)]


def naive(model, ids, n):
    return model.generate_naive(ids, n)


GREEDY = SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True)

CONFIGS = {
    "roomy": EngineConfig(num_blocks=128, block_size=16, max_batched_tokens=512),
    "tight_memory": EngineConfig(num_blocks=14, block_size=8, max_batched_tokens=128),
    "chunked_prefill": EngineConfig(num_blocks=128, block_size=16, max_batched_tokens=7),
    "block_size_1": EngineConfig(num_blocks=600, block_size=1, max_batched_tokens=64),
    "block_size_5_no_prefix": EngineConfig(num_blocks=100, block_size=5, max_batched_tokens=33,
                                           enable_prefix_caching=False),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_engine_matches_naive(name):
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), CONFIGS[name])
    ps = prompts(10, seed=1)
    seqs = eng.generate(ps, GREEDY)
    for p, s in zip(ps, seqs):
        assert s.output_ids == naive(model, p, 24), f"mismatch in config {name}"
        assert s.finish_reason == "length"
    assert eng.bm.num_used == 0, "all blocks must be returned when idle"
    if name == "tight_memory":
        assert eng.scheduler.total_preemptions > 0, "tight config should force preemption"


def test_prefix_cache_hits_and_correctness():
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=64, block_size=4))
    shared = list(range(1, 33))  # 32-token shared prefix = 8 full blocks
    ps = [shared + [40 + i, 41 + i] for i in range(6)]
    first = eng.generate([ps[0]], GREEDY)[0]
    rest = eng.generate(ps[1:], GREEDY)
    for p, s in zip(ps, [first] + rest):
        assert s.output_ids == naive(model, p, 24)
    assert all(s.cached_tokens == 32 for s in rest)
    assert eng.prefix_hit_rate() > 0.5


def test_staggered_arrivals():
    """Requests that arrive while others are mid-generation (continuous batching)."""
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=40, block_size=8))
    ps = prompts(8, seed=3)
    seqs = []
    for p in ps:
        seqs.append(eng.add_request(p, GREEDY))
        for _ in range(3):
            eng.step()
    while eng.has_work():
        eng.step()
    for p, s in zip(ps, seqs):
        assert s.output_ids == naive(model, p, 24)


def test_eos_and_max_tokens():
    model = make_model()
    tok = FakeTokenizer(64)
    eng = LLMEngine(model, tok, EngineConfig())
    p = prompts(1, seed=5)[0]
    ref = naive(model, p, 40)
    # force an EOS by picking whatever greedy token comes 5th as the "eos"
    tok.eos_id = ref[4]
    s = eng.generate([p], SamplingParams(max_tokens=40, temperature=0.0))[0]
    first = ref.index(tok.eos_id)
    assert s.output_ids == ref[: first + 1]
    assert s.finish_reason == "stop"


def test_seeded_sampling_is_reproducible():
    model = make_model()
    ps = prompts(4, seed=7)
    sp = [SamplingParams(max_tokens=16, temperature=0.9, top_p=0.9, top_k=20, seed=i, ignore_eos=True) for i in range(4)]
    a = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=64)).generate(ps, sp)
    b = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=20, block_size=4, max_batched_tokens=9)).generate(ps, sp)
    assert [s.output_ids for s in a] == [s.output_ids for s in b]


def test_abort_frees_memory():
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig())
    s = eng.add_request(prompts(1)[0], SamplingParams(max_tokens=100, temperature=0.0, ignore_eos=True))
    eng.step()
    eng.step()
    assert eng.bm.num_used > 0
    eng.abort(s.request_id)
    assert eng.bm.num_used == 0 and s.finish_reason == "abort"
    assert not eng.has_work()


def test_request_longer_than_cache_is_capped_not_stuck():
    """A cache smaller than max_seq_len must cap length instead of preempting forever."""
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=4, block_size=4))  # 16 slots
    s = eng.generate([[1, 2, 3]], SamplingParams(max_tokens=100, temperature=0.0, ignore_eos=True))[0]
    assert s.finish_reason == "length" and s.num_tokens == 16
    assert s.output_ids == naive(model, [1, 2, 3], 13)


def test_abort_emits_finished_event():
    model = make_model()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig())
    events = []
    eng.listeners.append(events.append)
    s = eng.add_request([1, 2, 3], SamplingParams(max_tokens=50, ignore_eos=True))
    eng.step()
    eng.abort(s.request_id)
    assert any(e["type"] == "finished" and e["reason"] == "abort" for e in events)
