"""Int8 weight-only quantization, from scratch.

Each Linear layer's weight matrix W [out, in] is stored as
    W_int8 [out, in]  (whole numbers from -127 to 127)
    scale  [out]      (one float per output row)
so that W is approximately W_int8 * scale[:, None]. That is 4x smaller than
float32. At run time the int8 weights are turned back into floats just before
the matrix multiply ("dequantize on the fly").

Why per-row scales: one outlier weight only hurts the precision of its own
row instead of the whole matrix.

On a GPU, int8 kernels also make this faster. On this CPU path the win is
memory (the model and its weights take 4x less RAM and bandwidth); the speed
impact is measured honestly by bench/bench_quant.py.

See docs/08-quantization.md.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    def __init__(self, w_int8: torch.Tensor, scale: torch.Tensor, compute_dtype: torch.dtype):
        super().__init__()
        self.register_buffer("w_int8", w_int8)
        self.register_buffer("scale", scale)
        self.compute_dtype = compute_dtype
        self.in_features = w_int8.shape[1]
        self.out_features = w_int8.shape[0]

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> "Int8Linear":
        w = lin.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        w_int8 = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        return cls(w_int8, scale, lin.weight.dtype)

    def dequantize(self) -> torch.Tensor:
        return (self.w_int8.to(self.compute_dtype) * self.scale[:, None].to(self.compute_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize())


def quantize_int8(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> nn.Module:
    """Replace every nn.Linear (except names in `skip`) with Int8Linear, in place.

    The LM head is skipped by default: it is tied to the embedding table in
    Forge models, and the final scores are the most sensitive to rounding.
    """
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                setattr(module, child_name, Int8Linear.from_linear(child))
    return model


def model_bytes(model: nn.Module) -> int:
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen or t.dtype == torch.bool:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    # rope cos/sin tables are buffers too, but they are not weights
    rope = getattr(model, "rope", None)
    if rope is not None:
        total -= sum(b.numel() * b.element_size() for b in rope.buffers())
    return total
