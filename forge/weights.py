"""Saving and loading model checkpoints.

A Forge checkpoint is a directory:
  config.json        model shape (ModelConfig)
  model.safetensors  the weights
  tokenizer.json     the BPE merges (Forge models only)

`load_hf_llama` reads a Hugging Face Llama-format directory (config.json +
*.safetensors), e.g. SmolLM2 or TinyLlama downloaded on Colab. Because Forge
uses the same parameter names as HF's LlamaForCausalLM (minus the "model."
prefix), the mapping is a simple rename.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import ModelConfig, Transformer
from .tokenizer import Tokenizer


def save_checkpoint(model: Transformer, tok: Tokenizer | None, out_dir: str | Path, extra: dict | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg.to_dict()
    if extra:
        cfg["_meta"] = extra
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    if model.cfg.tie_embeddings:
        state.pop("lm_head.weight", None)  # shared with embed_tokens
    save_file(state, str(out / "model.safetensors"))
    if tok is not None:
        tok.save(out / "tokenizer.json")


def load_checkpoint(ckpt_dir: str | Path, dtype: torch.dtype = torch.float32):
    d = Path(ckpt_dir)
    raw = json.loads((d / "config.json").read_text())
    if "model_type" in raw:  # looks like a Hugging Face config
        return load_hf_llama(d, dtype)
    raw.pop("_meta", None)
    cfg = ModelConfig(**raw)
    model = Transformer(cfg)
    state = load_file(str(d / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
    if missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.to(dtype).eval()
    tok = Tokenizer.load(d / "tokenizer.json") if (d / "tokenizer.json").exists() else None
    return model, tok


def hf_config_to_forge(hf: dict) -> ModelConfig:
    if hf.get("model_type") not in ("llama", "mistral", "qwen2"):
        raise ValueError(f"unsupported model_type {hf.get('model_type')!r}")
    if hf.get("rope_scaling"):
        raise ValueError("rope_scaling is not supported yet")
    return ModelConfig(
        vocab_size=hf["vocab_size"],
        dim=hf["hidden_size"],
        n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf.get("num_key_value_heads", hf["num_attention_heads"]),
        ffn_hidden=hf["intermediate_size"],
        max_seq_len=min(hf.get("max_position_embeddings", 2048), 8192),
        rope_theta=hf.get("rope_theta", 10000.0),
        norm_eps=hf.get("rms_norm_eps", 1e-5),
        tie_embeddings=hf.get("tie_word_embeddings", False),
    )


def load_hf_llama(hf_dir: str | Path, dtype: torch.dtype = torch.float32):
    """Load a HF Llama-format checkpoint. Returns (model, None).

    The tokenizer is not loaded: HF models ship their own tokenizer, which you
    can pass in via a thin adapter (see docs/10-real-models.md).
    """
    d = Path(hf_dir)
    hf = json.loads((d / "config.json").read_text())
    cfg = hf_config_to_forge(hf)
    if hf.get("model_type") == "qwen2":
        raise ValueError("qwen2 uses q/k/v biases, which Forge does not model yet")
    state: dict[str, torch.Tensor] = {}
    for f in sorted(d.glob("*.safetensors")):
        for k, v in load_file(str(f)).items():
            state[k.removeprefix("model.")] = v
    model = Transformer(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
    unexpected = [u for u in unexpected if "rotary_emb" not in u]
    if missing or unexpected:
        raise ValueError(f"HF load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    if cfg.tie_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    model.to(dtype).eval()
    return model, None
