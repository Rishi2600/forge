"""Make a deliberately broken model version (for rollback demos and tests).

  python -m forge.lab.corrupt --out checkpoints/main_broken --noise 1.2

Adds Gaussian noise (scaled to each weight matrix's own spread) to every
weight. The model still runs at full speed and never errors, so latency and
error-rate gates see nothing wrong. Only a QUALITY gate notices that it now
writes gibberish. That is exactly the failure an eval-gated rollout exists
to catch.
"""

from __future__ import annotations

import argparse

import torch

from ..weights import load_checkpoint, save_checkpoint


def corrupt(model, noise: float, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.add_(torch.randn(p.shape, generator=g) * p.std() * noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--out", default="checkpoints/main_broken")
    ap.add_argument("--noise", type=float, default=1.2)
    args = ap.parse_args()
    model, tok = load_checkpoint(args.model)
    corrupt(model, args.noise)
    save_checkpoint(model, tok, args.out, extra={"corrupted_from": args.model, "noise": args.noise})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
