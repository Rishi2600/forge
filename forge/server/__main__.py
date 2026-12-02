"""Start the Forge server.

  python -m forge.server --model checkpoints/main --draft checkpoints/draft
  python -m forge.server --model checkpoints/main --quantize int8
"""

from __future__ import annotations

import argparse
import random

import torch
import uvicorn

from ..data import load_speeches
from ..engine import EngineConfig, LLMEngine
from ..quant import quantize_int8
from ..weights import load_checkpoint
from .app import create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--draft", default=None, help="draft model dir for speculative decoding")
    ap.add_argument("--spec-k", type=int, default=2, help="draft tokens per step (2 measured best on CPU)")
    ap.add_argument("--quantize", choices=["none", "int8"], default="none")
    ap.add_argument("--num-blocks", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-batched-tokens", type=int, default=256)
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--step-delay-ms", type=float, default=0.0, help="slow motion for the console")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data", default="data/tinyshakespeare.txt", help="source of demo prompts")
    ap.add_argument("--adapters-dir", default=None, help="load every LoRA adapter in this folder")
    ap.add_argument("--adapter", action="append", default=[], help="load one LoRA adapter (repeatable)")
    ap.add_argument("--model-name", default="forge-shakespeare")
    # used by Forge Cluster
    ap.add_argument("--replica-id", default=None)
    ap.add_argument("--version", default=None)
    ap.add_argument("--fault-latency-ms", type=float, default=0.0, help="testing: delay every API request")
    ap.add_argument("--fault-error-rate", type=float, default=0.0, help="testing: fail this share of requests")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok = load_checkpoint(args.model)
    if tok is None:
        raise SystemExit("this checkpoint has no tokenizer.json (HF models need a tokenizer adapter)")
    if args.quantize == "int8":
        quantize_int8(model)
    draft = None
    if args.draft:
        draft, _ = load_checkpoint(args.draft)
    cfg = EngineConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                       max_batched_tokens=args.max_batched_tokens, max_num_seqs=args.max_num_seqs,
                       enable_prefix_caching=not args.no_prefix_caching,
                       spec_k=args.spec_k if draft is not None else 0)
    engine = LLMEngine(model, tok, cfg, draft_model=draft)
    adapter_dirs = list(args.adapter)
    if args.adapters_dir:
        from pathlib import Path

        adapter_dirs += sorted(str(p.parent) for p in Path(args.adapters_dir).glob("*/adapter_config.json"))
    for d in adapter_dirs:
        print(f"loaded adapter {engine.load_adapter(d)!r} from {d}")

    demo = []
    try:
        speeches = load_speeches(args.data)
        rng = random.Random(0)
        for s in rng.sample(speeches, min(400, len(speeches))):
            head = s.split("\n", 1)[0]
            if head.endswith(":") and len(head) < 30:
                demo.append(head + "\n")
        demo = sorted(set(demo))
    except OSError:
        pass

    replica = {"id": args.replica_id, "version": args.version} if args.replica_id else None
    faults = {"latency_ms": args.fault_latency_ms, "error_rate": args.fault_error_rate}
    app = create_app(engine, model_name=args.model_name, demo_prompts=demo or None, replica=replica, faults=faults)
    app.state.runner.step_delay = args.step_delay_ms / 1000
    print(f"Forge serving on http://{args.host}:{args.port}  (console at /, API at /v1)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
