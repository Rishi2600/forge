"""Int8 quantization stays close to the original; HF Llama weights load exactly."""

import json

import pytest
import torch
from safetensors.torch import save_file

from forge.engine import EngineConfig, LLMEngine, SamplingParams
from forge.quant import Int8Linear, model_bytes, quantize_int8
from forge.weights import load_checkpoint, load_hf_llama, save_checkpoint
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


def _write_hf_dir(tmp_path, m, tie):
    cfg = m.cfg
    hf_cfg = {
        "model_type": "llama", "vocab_size": cfg.vocab_size, "hidden_size": cfg.dim,
        "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads, "intermediate_size": cfg.ffn_hidden,
        "max_position_embeddings": cfg.max_seq_len, "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.norm_eps, "tie_word_embeddings": tie,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg))
    state = {}
    for k, v in m.state_dict().items():
        if k == "lm_head.weight":
            if not tie:
                state[k] = v.clone()
            continue
        state["model." + k] = v.clone()
    save_file(state, str(tmp_path / "model.safetensors"))


@pytest.mark.parametrize("tie", [True, False])
def test_hf_llama_layout_loads(tmp_path, tie):
    m = make_model(dtype=torch.float32)
    _write_hf_dir(tmp_path, m, tie)
    m2, _ = load_hf_llama(tmp_path)
    x = torch.randint(0, 64, (1, 12))
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_matches_transformers_llama(tmp_path):
    """If Hugging Face transformers is installed, compare logits to LlamaForCausalLM."""
    transformers = pytest.importorskip("transformers")
    hf_cfg = transformers.LlamaConfig(
        vocab_size=97, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=False,
        attention_bias=False, mlp_bias=False,
    )
    torch.manual_seed(0)
    hf = transformers.LlamaForCausalLM(hf_cfg).eval()
    hf.save_pretrained(tmp_path, safe_serialization=True)
    ours, _ = load_hf_llama(tmp_path)
    x = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        ref = hf(x).logits
        out = ours(x)
    assert torch.allclose(ref, out, atol=1e-4), (ref - out).abs().max()
