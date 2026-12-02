"""Saving and loading model checkpoints.

A Forge checkpoint is a directory:
  config.json        model shape (ModelConfig)
  model.safetensors  the weights
  tokenizer.json     the BPE merges (Forge models only)

Parameter names match Hugging Face's LlamaForCausalLM (minus the "model."
prefix), which keeps the door open to loading real Llama-family weights.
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
