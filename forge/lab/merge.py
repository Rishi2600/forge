"""Merge a LoRA adapter into the base weights and save a full checkpoint.

  python -m forge.lab.merge --adapter checkpoints/adapters/rhymer --out checkpoints/main_rhymer

A merged model needs no adapter at serving time (W' = W + B A * scale), which
makes it a normal "model version" the cluster can deploy and canary.
"""

from __future__ import annotations

import argparse
import json

from ..weights import load_checkpoint, save_checkpoint
from .lora import attach_adapter, merge_adapter, strip_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, tok = load_checkpoint(args.model)
    name, cfg = attach_adapter(model, args.adapter)
    merge_adapter(model, name)
    strip_lora(model)
    save_checkpoint(model, tok, args.out, extra={"merged_from": args.model, "adapter": args.adapter,
                                                 "adapter_config": {k: v for k, v in cfg.items() if k != "grpo"}})
    print(json.dumps({"merged": args.adapter, "into": args.out}))


if __name__ == "__main__":
    main()
