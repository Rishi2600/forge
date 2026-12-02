"""LoRA: Low-Rank Adaptation, from scratch, with multi-adapter routing.

Fine-tuning normally changes every weight W. LoRA freezes W and learns a small
correction instead:

    y = W x + (B (A x)) * (alpha / r)

A is [r, in] and B is [out, r] with a small rank r (8 here), so the
correction has r*(in+out) numbers instead of in*out. For our model, an
adapter on all 7 projection layers of all 6 blocks is ~227k numbers: under
5% of the model, a ~0.9 MB file.

B starts at zero, so a fresh adapter changes nothing until it is trained.

Multi-adapter routing (used by the engine for multi-LoRA serving):
one LoRALinear can hold many adapters at once. Before a forward pass the
engine sets `routes`, a list of (adapter_name, row_indices). Every row of the
flat batch gets the base output plus *its own* adapter's correction, so
requests using different adapters share a single batch, the way S-LoRA and
Punica serve thousands of fine-tunes from one base model.

See docs/12-lora.md and docs/13-multi-lora-serving.md.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scales: dict[str, float] = {}
        self.dropout = 0.0
        self.routes: list[tuple[str, torch.Tensor | None]] | None = None

    @property
    def weight(self):  # so code that inspects .weight (dtype etc.) still works
        return self.base.weight if hasattr(self.base, "weight") else self.base.dequantize()

    def add(self, name: str, rank: int, alpha: float, A: torch.Tensor | None = None,
            B: torch.Tensor | None = None, trainable: bool = False) -> None:
        dtype = self.weight.dtype
        if A is None:
            A = torch.empty(rank, self.in_features)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        if B is None:
            B = torch.zeros(self.out_features, rank)
        self.lora_A[name] = nn.Parameter(A.to(dtype), requires_grad=trainable)
        self.lora_B[name] = nn.Parameter(B.to(dtype), requires_grad=trainable)
        self.scales[name] = alpha / rank

    def remove(self, name: str) -> None:
        del self.lora_A[name]
        del self.lora_B[name]
        self.scales.pop(name, None)

    def delta(self, name: str) -> torch.Tensor:
        """The full weight change this adapter represents: B @ A * scale."""
        return (self.lora_B[name] @ self.lora_A[name]) * self.scales[name]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.routes:
            return out
        for name, rows in self.routes:
            if name not in self.lora_A:
                continue
            A, B, s = self.lora_A[name], self.lora_B[name], self.scales[name]
            if rows is None:  # every row uses this adapter (training, evals)
                xa = nn.functional.dropout(x, self.dropout, self.training) if self.dropout else x
                out = out + (xa @ A.t()) @ B.t() * s
            else:  # engine mode: x is a flat [T, in] batch, only `rows` use it
                out[rows] += (x[rows] @ A.t()) @ B.t() * s
        return out


# ------------------------------------------------------------------ helpers
def inject_lora(model: nn.Module, targets=DEFAULT_TARGETS) -> list[str]:
    """Wrap every target projection in a LoRALinear (idempotent). Returns wrapped names."""
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, LoRALinear) or child_name not in targets:
                continue
            if hasattr(child, "in_features") and hasattr(child, "out_features"):
                setattr(module, child_name, LoRALinear(child))
                wrapped.append(full)
    return wrapped


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def set_routes(model: nn.Module, routes) -> None:
    for m in lora_modules(model).values():
        m.routes = routes


@contextmanager
def use_adapter(model: nn.Module, name: str | None):
    """Run every row through adapter `name` inside the block (None = base model)."""
    mods = lora_modules(model)
    old = {k: m.routes for k, m in mods.items()}
    for m in mods.values():
        m.routes = [(name, None)] if name else None
    try:
        yield
    finally:
        for k, m in mods.items():
            m.routes = old[k]


def add_adapter(model: nn.Module, name: str, rank: int = 8, alpha: float = 16.0,
                targets=DEFAULT_TARGETS, trainable: bool = True, dropout: float = 0.0) -> list[nn.Parameter]:
    """Create a fresh (zero-effect) adapter. Returns its trainable parameters."""
    inject_lora(model, targets)
    params = []
    for path, m in lora_modules(model).items():
        if path.rsplit(".", 1)[-1] in targets:
            m.add(name, rank, alpha, trainable=trainable)
            m.dropout = dropout
            params += [m.lora_A[name], m.lora_B[name]]
    return params


def adapter_names(model: nn.Module) -> set[str]:
    names = set()
    for m in lora_modules(model).values():
        names |= set(m.lora_A.keys())
    return names


def save_adapter(model: nn.Module, name: str, out_dir: str | Path, config: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for path, m in lora_modules(model).items():
        if name in m.lora_A:
            tensors[f"{path}.lora_A"] = m.lora_A[name].detach().float().contiguous()
            tensors[f"{path}.lora_B"] = m.lora_B[name].detach().float().contiguous()
    save_file(tensors, str(out / "adapter.safetensors"))
    cfg = {"name": name, **config}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return out


def attach_adapter(model: nn.Module, adapter_dir: str | Path, name: str | None = None) -> tuple[str, dict]:
    """Load a saved adapter into `model` (frozen). Returns (name, config)."""
    d = Path(adapter_dir)
    cfg = json.loads((d / "adapter_config.json").read_text())
    name = name or cfg["name"]
    tensors = load_file(str(d / "adapter.safetensors"))
    targets = tuple(cfg.get("targets", DEFAULT_TARGETS))
    inject_lora(model, targets)
    mods = lora_modules(model)
    for key in tensors:
        if key.endswith(".lora_A"):
            path = key[: -len(".lora_A")]
            if path not in mods:
                raise ValueError(f"adapter {name!r} targets unknown module {path}")
            mods[path].add(name, cfg["rank"], cfg["alpha"], tensors[key], tensors[path + ".lora_B"])
    return name, cfg


def merge_adapter(model: nn.Module, name: str) -> None:
    """Fold an adapter into the base weights permanently (W += B A * scale)."""
    for m in lora_modules(model).values():
        if name in m.lora_A:
            if not isinstance(m.base, nn.Linear):
                raise ValueError("can only merge into float nn.Linear layers")
            with torch.no_grad():
                m.base.weight += m.delta(name).to(m.base.weight.dtype)
            m.remove(name)


def strip_lora(model: nn.Module) -> None:
    """Replace LoRALinear wrappers that hold no adapters with their base layer."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear) and len(child.lora_A) == 0:
                setattr(module, child_name, child.base)
