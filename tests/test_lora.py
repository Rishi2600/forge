"""LoRA adapters: training touches only the adapter, multi-LoRA batches are exact,
and the prefix cache never mixes K/V computed under different adapters."""

import pytest
import torch

from forge.engine import EngineConfig, LLMEngine, SamplingParams
from forge.lab.lora import (add_adapter, attach_adapter, lora_modules, merge_adapter, save_adapter,
                            strip_lora, use_adapter)
from tests.conftest import FakeTokenizer, make_model
from tests.test_engine import prompts

GREEDY = SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True)


def randomise_adapter(model, name, seed):
    g = torch.Generator().manual_seed(seed)
    for m in lora_modules(model).values():
        if name in m.lora_B:
            with torch.no_grad():
                m.lora_B[name].copy_(torch.randn(m.lora_B[name].shape, generator=g, dtype=m.lora_B[name].dtype) * 0.5)


def model_with_adapters(names=("a", "b")):
    model = make_model()
    for i, n in enumerate(names):
        add_adapter(model, n, rank=4, alpha=8, trainable=False)
        randomise_adapter(model, n, seed=i + 1)
    return model


def ref(model, ids, adapter, n=16):
    with use_adapter(model, adapter):
        return model.generate_naive(ids, n)


def test_fresh_adapter_changes_nothing():
    model = make_model()
    x = torch.randint(0, 64, (1, 12))
    before = model(x)
    add_adapter(model, "z", rank=4)
    with use_adapter(model, "z"):
        assert torch.allclose(model(x), before)  # B starts at zero


def test_adapter_actually_changes_output():
    model = model_with_adapters()
    x = torch.randint(0, 64, (1, 12))
    with use_adapter(model, "a"):
        a = model(x)
    assert not torch.allclose(a, model(x))


def register(eng, names):
    from forge.engine.engine import AdapterInfo

    for n in names:
        eng.adapters[n] = AdapterInfo(n, "<memory>", {})


@pytest.mark.parametrize("spec", [False, True])
def test_multi_lora_batch_matches_reference(spec):
    model = model_with_adapters()
    draft = make_model(dim=16, layers=1, heads=2, kv_heads=1, ffn=32, seed=9) if spec else None
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=64, block_size=4, spec_k=3 if spec else 0),
                    draft_model=draft)
    register(eng, ["a", "b"])
    ps = prompts(9, seed=21)
    adapters = [None, "a", "b"] * 3
    seqs = [eng.add_request(p, GREEDY, adapter=a) for p, a in zip(ps, adapters)]
    while eng.has_work():
        eng.step()
    for p, a, s in zip(ps, adapters, seqs):
        assert s.output_ids == ref(model, p, a), f"adapter {a} mismatch"


def test_prefix_cache_is_isolated_per_adapter():
    model = model_with_adapters()
    eng = LLMEngine(model, FakeTokenizer(64), EngineConfig(num_blocks=64, block_size=4))
    register(eng, ["a", "b"])
    p = list(range(1, 30))
    base = eng.generate([p], GREEDY)[0]
    sa = eng.add_request(p, GREEDY, adapter="a")
    while eng.has_work():
        eng.step()
    sa2 = eng.add_request(p, GREEDY, adapter="a")
    while eng.has_work():
        eng.step()
    assert base.output_ids == ref(model, p, None)
    assert sa.output_ids == ref(model, p, "a")
    assert sa.cached_tokens == 0, "adapter request must not reuse base-model KV blocks"
    assert sa2.cached_tokens > 0, "same adapter + same prompt should hit the cache"
    assert sa2.output_ids == sa.output_ids


def test_unknown_adapter_rejected():
    eng = LLMEngine(make_model(), FakeTokenizer(64), EngineConfig())
    with pytest.raises(ValueError):
        eng.add_request([1, 2, 3], GREEDY, adapter="nope")


def test_save_attach_and_merge(tmp_path):
    model = model_with_adapters(("a",))
    save_adapter(model, "a", tmp_path / "a", {"rank": 4, "alpha": 8, "targets": ["q_proj", "k_proj", "v_proj",
                                                                                   "o_proj", "gate_proj", "up_proj",
                                                                                   "down_proj"]})
    x = torch.randint(0, 64, (1, 10))
    with use_adapter(model, "a"):
        want = model(x)
    fresh = make_model()  # same seed = same base weights
    name, _ = attach_adapter(fresh, tmp_path / "a")
    with use_adapter(fresh, name):
        assert torch.allclose(fresh(x), want, atol=1e-6)
    eng = LLMEngine(fresh, FakeTokenizer(64), EngineConfig())
    eng.load_adapter(tmp_path / "a", name="a2")
    s = eng.generate([[1, 2, 3]], GREEDY)[0]
    assert s.output_ids == fresh.generate_naive([1, 2, 3], 16)
    merge_adapter(fresh, "a")
    merge_adapter(fresh, "a2") if "a2" in next(iter(lora_modules(fresh).values())).lora_A else None
    strip_lora(fresh)
    assert not lora_modules(fresh)


def test_merge_equals_adapter():
    model = model_with_adapters(("a",))
    x = torch.randint(0, 64, (1, 10))
    with use_adapter(model, "a"):
        want = model(x)
    merge_adapter(model, "a")
    strip_lora(model)
    assert torch.allclose(model(x), want, atol=1e-6)


def test_sft_trains_only_the_adapter():
    from forge.lab.sft import speaker_split
    from forge.tokenizer import Tokenizer
    from tests.test_tokenizer_blocks import TEXT

    tok = Tokenizer.train(TEXT, 300)
    model = make_model(vocab=tok.vocab_size, dtype=torch.float32)
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    for p in model.parameters():
        p.requires_grad_(False)
    params = add_adapter(model, "t", rank=4, alpha=8)
    opt = torch.optim.AdamW(params, lr=1e-2)
    ids = torch.tensor(tok.encode(TEXT))
    with use_adapter(model, "t"):
        for _ in range(3):
            _, loss = model(ids[:64].unsqueeze(0), targets=ids[1:65].unsqueeze(0))
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = {k.replace(".base.", "."): v for k, v in model.state_dict().items() if "lora_" not in k}
    for k, v in base_state.items():
        assert torch.equal(after[k], v), f"base weight {k} changed"
    train, held = speaker_split(["A:\nx\n", "B:\ny\n", "A:\nz\n"] * 10, ["A"])
    assert held and all(s.startswith("A:") for s in train + held)
