"""Int8 quantization stays close to the original and is smaller; checkpoints round-trip."""

import torch

from forge.engine import EngineConfig, LLMEngine, SamplingParams
from forge.quant import Int8Linear, model_bytes, quantize_int8
from forge.weights import load_checkpoint, save_checkpoint
from tests.conftest import FakeTokenizer, make_model


def test_int8_quant_close_and_smaller():
    m = make_model(dtype=torch.float32, dim=64, ffn=128)
    x = torch.randint(0, 64, (2, 20))
    ref = m(x)
    before = model_bytes(m)
    quantize_int8(m)
    assert any(isinstance(mod, Int8Linear) for mod in m.modules())
    out = m(x)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.02, f"relative error {rel:.4f}"
    assert model_bytes(m) < 0.5 * before


def test_quantized_model_runs_in_engine():
    m = quantize_int8(make_model(dtype=torch.float32))
    eng = LLMEngine(m, FakeTokenizer(64), EngineConfig())
    s = eng.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True))[0]
    assert s.output_ids == m.generate_naive([1, 2, 3, 4], 8)


def test_forge_checkpoint_roundtrip(tmp_path):
    m = make_model(dtype=torch.float32)
    save_checkpoint(m, None, tmp_path)
    m2, tok = load_checkpoint(tmp_path)
    x = torch.randint(0, 64, (1, 10))
    assert torch.allclose(m(x), m2(x))
    assert tok is None
