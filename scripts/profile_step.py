"""Where does an engine step spend its time?

  python scripts/profile_step.py                 # 8 and 32 concurrent requests
  python scripts/profile_step.py --requests 64 --tokens 128 --top-ops 15

Runs a decode-heavy workload (short prompts, long answers) and splits the
wall-clock time of every engine step into:

  schedule   the scheduler choosing who runs (forge/engine/scheduler.py)
  prepare    building the flat batch: token ids, positions, cache slots,
             the AttnContext (forge/engine/engine.py::_forward)
  attention  paged attention inside the model (forge/engine/attention.py)
  model      everything else in the forward pass: embeddings, projections,
             MLPs, norms, LM head (forge/model.py)
  sample     turning logits into tokens (forge/engine/sampler.py)
  other      the rest of step(): bookkeeping, detokenisation, events

Then it lists the slowest PyTorch operations inside one forward pass.
This is lesson 0 of the Forge course: measure before you optimise.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.engine import EngineConfig, LLMEngine, SamplingParams  # noqa: E402
from forge.engine import attention as attn_mod  # noqa: E402
from forge.engine import engine as engine_mod  # noqa: E402
from forge.weights import load_checkpoint  # noqa: E402

TIMES: dict[str, float] = defaultdict(float)


def timed(name, fn):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            TIMES[name] += time.perf_counter() - t0
    return wrapper


_SHARED_DONE = False


def instrument(engine: LLMEngine) -> None:
    """Wrap the interesting functions with timers (no changes to Forge itself).

    Class-level and module-level functions (shared by every engine) are wrapped
    once; per-engine methods are wrapped on each new engine.
    """
    global _SHARED_DONE
    if not _SHARED_DONE:
        attn_mod.AttnContext.attend = timed("attention", attn_mod.AttnContext.attend)
        engine_mod.sample = timed("sample", engine_mod.sample)
        _SHARED_DONE = True
    engine.scheduler.schedule = timed("schedule", engine.scheduler.schedule)
    engine._forward = timed("_forward_total", engine._forward)
    model = engine.model
    if not getattr(model, "_profiled", False):  # the same model object is reused across runs
        model.forward = timed("_model_total", model.forward)
        model._profiled = True


def run(model, tok, n_requests: int, n_tokens: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    TIMES.clear()
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=2048, max_num_seqs=max(64, n_requests),
                                             max_batched_tokens=2048))
    instrument(eng)
    prompts = [f"{name}:\n" for name in ["ROMEO", "JULIET", "MENENIUS", "LUCIO"] * (n_requests // 4 + 1)][:n_requests]
    sp = [SamplingParams(max_tokens=n_tokens, temperature=0.8, seed=i, ignore_eos=True) for i in range(n_requests)]
    for p, s in zip(prompts, sp):
        eng.add_request(p, s)
    steps, t0 = 0, time.perf_counter()
    while eng.has_work():
        eng.step()
        steps += 1
    wall = time.perf_counter() - t0
    model_total = TIMES["_model_total"]
    forward_total = TIMES["_forward_total"]
    parts = {
        "schedule": TIMES["schedule"],
        "prepare": forward_total - model_total,
        "attention": TIMES["attention"],
        "model": model_total - TIMES["attention"],
        "sample": TIMES["sample"],
    }
    parts["other"] = wall - sum(parts.values())
    return {"requests": n_requests, "steps": steps, "wall": wall, "tok_s": n_requests * n_tokens / wall,
            "ms_per_step": 1000 * wall / steps, "parts": parts}


def top_ops(model, tok, n_requests: int, k: int) -> None:
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=2048, max_num_seqs=max(64, n_requests), max_batched_tokens=2048))
    for i in range(n_requests):
        eng.add_request("ROMEO:\n", SamplingParams(max_tokens=64, seed=i, ignore_eos=True))
    for _ in range(4):  # get past prefill so we profile pure decode steps
        eng.step()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for _ in range(10):
            eng.step()
    print(f"\nTop {k} PyTorch ops over 10 decode steps ({n_requests} requests):")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=k, max_name_column_width=38))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--requests", type=int, nargs="*", default=[8, 32])
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--top-ops", type=int, default=12)
    args = ap.parse_args()
    model, tok = load_checkpoint(args.model)
    print(f"model {model.num_params() / 1e6:.1f}M params, {args.threads} threads, {args.tokens} tokens per request\n")
    for n in args.requests:
        r = run(model, tok, n, args.tokens, args.threads)
        print(f"{n:3d} requests: {r['tok_s']:7.0f} tok/s, {r['ms_per_step']:6.2f} ms/step over {r['steps']} steps")
        total = r["wall"]
        for name, t in sorted(r["parts"].items(), key=lambda x: -x[1]):
            bar = "#" * int(40 * t / total)
            print(f"      {name:9s} {100 * t / total:5.1f}%  {bar}")
        print()
    if args.top_ops:
        top_ops(model, tok, args.requests[-1], args.top_ops)


if __name__ == "__main__":
    main()
