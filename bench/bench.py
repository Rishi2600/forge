"""Forge benchmarks: every optimisation measured against its baseline.

  python bench/bench.py --model checkpoints/main --draft checkpoints/draft

Writes bench/results.json. Numbers are from a 2-core CPU
and tiny models, where fixed per-step overhead (Python, small matmuls) is a
big share of the cost. Trends are what matter; absolute numbers will look
very different on a GPU with a real model.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.data import encode_corpus, load_speeches, split  # noqa: E402
from forge.engine import EngineConfig, LLMEngine, SamplingParams  # noqa: E402
from forge.quant import model_bytes, quantize_int8  # noqa: E402
from forge.weights import load_checkpoint  # noqa: E402


def timed(fn, repeat=1):
    times = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times)


def demo_prompts(speeches, n, rng):
    picks = rng.sample(speeches, n)
    return [s[: rng.randint(20, 120)] for s in picks]


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, seq_len=256, max_windows=40) -> float:
    model.eval()
    losses = []
    for start in range(0, min(len(ids) - seq_len - 1, max_windows * seq_len), seq_len):
        x = ids[start: start + seq_len].unsqueeze(0)
        y = ids[start + 1: start + 1 + seq_len].unsqueeze(0)
        _, loss = model(x, targets=y)
        losses.append(loss.item())
    return float(torch.tensor(losses).mean().exp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--draft", default="checkpoints/draft")
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="bench")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = random.Random(0)
    model, tok = load_checkpoint(args.model)
    draft, _ = load_checkpoint(args.draft)
    speeches = load_speeches(args.data)
    R: dict = {"model_params": model.num_params(), "draft_params": draft.num_params(), "threads": args.threads}
    gen_len = 64 if args.quick else 128
    greedy = SamplingParams(max_tokens=gen_len, temperature=0.0, ignore_eos=True)

    # 1) KV cache: naive recompute vs engine, one request
    prompt_ids = tok.encode(speeches[10][:200])
    _, t_naive = timed(lambda: model.generate_naive(prompt_ids, gen_len))
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=256))
    seq, t_eng = timed(lambda: eng.generate([prompt_ids], greedy)[0])
    naive_out = model.generate_naive(prompt_ids, gen_len)
    R["kv_cache"] = {"naive_tok_s": gen_len / t_naive, "engine_tok_s": gen_len / t_eng,
                     "speedup": t_naive / t_eng, "identical_output": seq.output_ids == naive_out}
    print("kv cache", R["kv_cache"])

    # 2) continuous batching: N requests one-by-one vs all at once
    R["batching"] = []
    for n in ([1, 8, 32] if args.quick else [1, 4, 16, 32, 64]):
        prompts = [tok.encode(p) for p in demo_prompts(speeches, n, rng)]
        sp = SamplingParams(max_tokens=gen_len, temperature=0.8, top_p=0.95, seed=1, ignore_eos=True)
        eng = LLMEngine(model, tok, EngineConfig(num_blocks=1024, max_num_seqs=64, max_batched_tokens=512))
        _, t_batched = timed(lambda: eng.generate(prompts, sp))
        seq_n = min(n, 4)  # sequential baseline is slow: time a few and extrapolate
        eng1 = LLMEngine(model, tok, EngineConfig(num_blocks=1024))

        def one_by_one():
            for p in prompts[:seq_n]:
                eng1.generate([p], sp)
        _, t_seq_part = timed(one_by_one)
        t_seq = t_seq_part * n / seq_n
        row = {"requests": n, "batched_tok_s": n * gen_len / t_batched,
               "sequential_tok_s": n * gen_len / t_seq, "speedup": t_seq / t_batched}
        R["batching"].append(row)
        print("batching", row)

    # 3) prefix caching: 16 requests sharing a long preamble
    preamble = tok.encode("".join(speeches[100:106]))[:240]
    prompts = [preamble + tok.encode(f"\n{name}:\n") for name in
               ["ROMEO", "JULIET", "HAMLET", "MENENIUS", "LUCIO", "ANGELO", "ISABELLA", "PAULINA",
                "PROSPERO", "MIRANDA", "GLOUCESTER", "BUCKINGHAM", "NORFOLK", "CATESBY", "TYRREL", "CLARENCE"]]
    sp = SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True)
    res = {}
    for on in (False, True):
        eng = LLMEngine(model, tok, EngineConfig(num_blocks=512, enable_prefix_caching=on, max_batched_tokens=512))
        eng.generate([prompts[0]], sp)  # warm the cache with one request
        seqs, t = timed(lambda: eng.generate(prompts[1:], sp))
        ttft = statistics.mean(s.first_token_time - s.arrival for s in seqs)
        res["on" if on else "off"] = {"seconds": t, "mean_ttft_ms": ttft * 1000,
                                      "prompt_tokens_computed": eng.metrics.prompt_tokens,
                                      "hit_rate": eng.prefix_hit_rate()}
    res["ttft_speedup"] = res["off"]["mean_ttft_ms"] / res["on"]["mean_ttft_ms"]
    R["prefix_caching"] = res
    print("prefix", res)

    # 4) speculative decoding: single request, greedy and sampled.
    # Fresh engine per run, median of several runs. "tokens per pass" is the
    # hardware-independent number: how many tokens each main-model pass yields.
    R["speculative"] = []
    spec_len = 128 if args.quick else 256
    prompts_spec = [tok.encode(speeches[i][:150]) for i in (42, 77, 123)]
    for temp in (0.0, 0.8):
        base = None
        for k in (0, 2, 3, 4, 6):
            times, steps, prop, acc = [], 0, 0, 0
            for rep, p_ids in enumerate(prompts_spec):
                sp = SamplingParams(max_tokens=spec_len, temperature=temp, seed=3 + rep, ignore_eos=True)
                eng = LLMEngine(model, tok, EngineConfig(num_blocks=256, spec_k=k), draft_model=draft if k else None)
                _, t = timed(lambda: eng.generate([p_ids], sp)[0])
                times.append(t)
                steps += eng.metrics.steps
                prop += eng.spec_proposed
                acc += eng.spec_accepted
            tps = spec_len / statistics.median(times)
            if k == 0:
                base = tps
            row = {"temperature": temp, "k": k, "tok_s": tps, "speedup": tps / base,
                   "accept_rate": acc / prop if prop else 0.0,
                   "tokens_per_pass": spec_len * len(prompts_spec) / steps}
            R["speculative"].append(row)
            print("spec", row)

    # 5) int8 quantization: size, quality, speed
    ids = encode_corpus(tok, speeches)
    _, val = split(ids)
    ppl_fp32 = perplexity(model, val)
    bytes_fp32 = model_bytes(model)
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=256))
    _, t_fp = timed(lambda: eng.generate([prompt_ids], greedy))
    qmodel, _ = load_checkpoint(args.model)
    quantize_int8(qmodel)
    ppl_int8 = perplexity(qmodel, val)
    engq = LLMEngine(qmodel, tok, EngineConfig(num_blocks=256))
    _, t_q = timed(lambda: engq.generate([prompt_ids], greedy))
    R["int8"] = {"bytes_fp32": bytes_fp32, "bytes_int8": model_bytes(qmodel),
                 "compression": bytes_fp32 / model_bytes(qmodel),
                 "val_ppl_fp32": ppl_fp32, "val_ppl_int8": ppl_int8,
                 "fp32_tok_s": gen_len / t_fp, "int8_tok_s": gen_len / t_q}
    print("int8", R["int8"])

    out = Path(args.out)
    (out / "results.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
