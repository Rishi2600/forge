# Forge

**A from-scratch LLM platform: train a model, evaluate it, fine-tune it, teach it with RL, serve it with a vLLM-style engine, and run it as a self-healing, autoscaling cluster that rolls out new versions behind eval gates. Every layer is visible in a live console.**

Everything runs on a CPU with no downloads and no API keys: Forge trains its
own small Llama-style model on Shakespeare and builds every other layer on
top of it. Each piece is a real technique used in production systems,
written in readable PyTorch, tested, benchmarked, and explained for beginners.

**New here?** [LOCAL_SETUP.md](LOCAL_SETUP.md) gets it running on your
machine in about 10 minutes, and [docs/00-big-picture.md](docs/00-big-picture.md)
explains how it all fits together.

![Forge Cluster console](docs/img/cluster_rollback.png)
*The cluster console: the autoscaler has grown to 3 replicas under spike traffic, and a corrupted model version was canaried and automatically rolled back by the quality gate (errors and latency were fine; its answers were gibberish).*

![Forge engine console](docs/img/console.png)
*The engine console: 20 requests sharing one paged KV cache, speculative decoding on, prefix-cache hits.*

## The platform

```
   TRAIN            EVALUATE           IMPROVE                 SERVE                   OPERATE
 forge/train.py -> forge/lab/evals -> forge/lab/sft (LoRA)  -> forge/engine         -> forge/cluster
                                      forge/lab/grpo (RL)     multi-LoRA serving      routing, failover,
                                                                                      autoscaling, canary
```

### Engine (a small vLLM)

| Piece | What it is | Code | Doc |
|---|---|---|---|
| Tokenizer | byte-level BPE, trained from scratch | `forge/tokenizer.py` | [01](docs/01-tokenizer.md) |
| Model | Llama-style transformer: RoPE, RMSNorm, grouped-query attention, SwiGLU | `forge/model.py` | [02](docs/02-model.md) |
| Training | AdamW, warmup + cosine, bf16 on CPU, dropout, best-checkpoint saving | `forge/train.py` | [03](docs/03-training.md) |
| Sampling | temperature, top-k, top-p, per-request seeds | `forge/engine/sampler.py` | [04](docs/04-sampling.md) |
| Paged KV cache + prefix caching | block manager, block tables, chained block hashes, LRU reuse | `forge/engine/block_manager.py`, `attention.py` | [05](docs/05-paged-attention.md) |
| Continuous batching | per-step scheduling, chunked prefill, preemption by recompute | `forge/engine/scheduler.py`, `engine.py` | [06](docs/06-continuous-batching.md) |
| Speculative decoding | draft model + exact speculative sampling, shared block tables | `forge/engine/engine.py` | [07](docs/07-speculative-decoding.md) |
| Quantization | int8 weight-only, per-row scales | `forge/quant.py` | [08](docs/08-quantization.md) |
| Server + engine console | OpenAI-compatible API, SSE streaming, three.js live view | `forge/server/`, `console/` | [09](docs/09-server.md) |
| Real models | Hugging Face Llama-format loader, verified against `transformers` | `forge/weights.py` | [10](docs/10-real-models.md) |

### Lab (making models better)

| Piece | What it is | Code | Doc |
|---|---|---|---|
| Eval suite + leaderboard | rhyme, meter (CMU dictionary), repetition, stopping, perplexity, one quality score | `forge/lab/evals.py`, `poetry.py` | [11](docs/11-evals.md) |
| LoRA fine-tuning | 227k-parameter adapters (4.5% of the model), held-out early stopping, merging | `forge/lab/lora.py`, `sft.py` | [12](docs/12-lora.md) |
| Multi-LoRA serving | many adapters in one batch, adapter-salted prefix cache | `forge/lab/lora.py`, `engine.py` | [13](docs/13-multi-lora-serving.md) |
| RL with GRPO | group-relative advantages, clipped updates, KL to reference, engine rollouts, hack-resistant reward | `forge/lab/grpo.py` | [14](docs/14-rl-grpo.md) |

### Cluster (operating models)

| Piece | What it is | Code | Doc |
|---|---|---|---|
| Gateway + replicas | OpenAI-compatible front door over replica processes, health checks, draining | `forge/cluster/gateway.py`, `pool.py` | [15](docs/15-cluster.md) |
| Routing | prefix-affinity (rendezvous hashing), least-loaded, round-robin | `forge/cluster/router.py` | [15](docs/15-cluster.md) |
| Failover | continues an answer on another replica mid-stream when one dies | `forge/cluster/gateway.py` | [15](docs/15-cluster.md) |
| Autoscaler | sustained-load scale up/down, cooldown, self-healing | `forge/cluster/autoscaler.py` | [16](docs/16-autoscaling.md) |
| Canary rollouts | offline eval gate, 10/50/100% stages, error/latency/**live quality** gates, auto rollback, promotion | `forge/cluster/rollout.py`, `registry.py` | [17](docs/17-canary-rollouts.md) |
| Cluster console | 3D topology with live request particles, rollout gates, autoscaler log, leaderboard | `console/cluster.*` | [15](docs/15-cluster.md) |

## Quickstart

```bash
tar -xf forge.tar && cd forge
make setup      # .venv with CPU-only torch + everything else
make check      # verify install with one real generation
make serve      # engine + console    -> http://127.0.0.1:8000
make cluster    # cluster + console   -> http://127.0.0.1:9000
```

Full details, a guided cluster tour, native-Windows steps and troubleshooting
are in **[LOCAL_SETUP.md](LOCAL_SETUP.md)**. `make help` lists every target.

Both servers speak the OpenAI API, including LoRA adapters by model name:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="anything")
r = client.completions.create(model="forge-shakespeare:tempest", prompt="PROSPERO:\n", max_tokens=60)
print(r.choices[0].text)
```

## Results

All measured on 2 CPU cores.

### Engine ([bench/results.md](bench/results.md))

| Technique | Baseline | Forge | Gain |
|---|---|---|---|
| KV cache | naive recompute: 136 tok/s | 422 tok/s, identical output | **3.1x** |
| Continuous batching, 64 requests | one at a time: 381 tok/s | 2,613 tok/s | **6.9x** |
| Prefix caching, 15 requests sharing a 240-token preamble | 161 ms to first token, 3,941 prompt tokens computed | 15 ms, 341 computed | **10.8x** faster first token |
| Speculative decoding (k=2) | 1 token per main-model pass | 2.1 tokens per pass, 57% accepted | **1.2x** on this CPU |
| Int8 weights | 18.3 MB, perplexity 25.30 | 5.4 MB, perplexity 25.30 | **3.4x** smaller |

On a CPU with tiny models, a draft-model pass costs nearly as much as a
main-model pass, so speculation only pays at small k here; on a GPU with a
big main model the same mechanism gives the familiar 2 to 3x. Int8 is about
memory: on-the-fly dequantization makes it slower on CPU (doc 08).

### Lab ([lab/leaderboard.md](lab/leaderboard.md))

| Result | Numbers |
|---|---|
| **LoRA on an unseen play** (*The Tempest*) | held-out perplexity **52.1 -> 23.8** (2.2x) with 4.5% of the parameters, ~3 min of CPU training |
| LoRA on familiar text (control) | 12.4 -> 11.8: adapting to what the base already knows gains little |
| **Multi-LoRA serving** | base + 3 adapters in one batch, token-exact vs each reference, adapter-isolated prefix cache |
| **GRPO v1** (KL 0.04) | strict rhyme **0% -> 92%**, but collapsed onto "be / see / thee" and perplexity 25 -> 60: blocked by the deployment gate |
| GRPO v2 (KL 0.08 + variety rules) | rhyme 52%, sound variety 0.25 -> 0.48, perplexity 38.0: misses the gate (37.95) by a hair, and the gate was not loosened |
| **GRPO v3** (KL 0.15 + sound-repeat penalty, deployed) | quality **0.68 -> 0.79**, meter 75% -> 92%, endings 81% -> 98%, perplexity 30 (passes); rhyme only 2.3% |

Four genuine reward hacks were found and fixed along the way (stub-line
rhymes, one-line speeches, rhyme-family collapse twice). Each is now a
regression test. The three runs map the real trade-off between optimising a
reward and staying fluent; [doc 14](docs/14-rl-grpo.md) tells the whole story.

### Cluster

- **Failover:** a replica SIGKILLed 0.8 s into a 3-second streamed answer;
  the answer completed on another replica (`failovers: 1`), and the dead
  replica was replaced automatically.
- **Failing canary:** a version that errors on every request was rolled back
  automatically while **all 30 client requests succeeded** (failover).
- **Bad-quality canary:** a corrupted model with 0 errors and normal latency
  was rolled back at 10% traffic by the **live quality gate** (0.39 vs a
  0.59 limit). Only eval-gated rollouts catch this.
- **Healthy canary:** the RL-tuned `v3-rhymer` walked 10% -> 50% -> 100% with
  every gate green (live quality 0.69 vs stable's 0.66), got promoted, and the
  old version was drained without dropping requests.
- **Slow canary:** `v3-slow` was rolled back at 10% by the latency gate
  (p95 time-to-first-token 633 ms vs a 203 ms limit).
- **Autoscaling:** under spike traffic it scaled 1 -> 3 replicas, logging each
  reason ("load 53.0 > 3.0").

With 2 cores, extra replicas share the same CPU, so the cluster shows the
mechanics rather than more throughput. On an 8+ core machine run
`python -m forge.cluster --threads-per-replica 2 --max 6` to see real
scale-out.

## How we know it's correct

`make test` runs all 70 tests in about 30 seconds on 2 cores. Highlights:

- **Engine == naive model, token for token,** under memory pressure
  (preemption), chunked prefill, block size 1, prefix caching on and off,
  staggered arrivals, in float64.
- **Speculative decoding changes speed, never output:** exact greedy
  equality for k = 1, 3, 5, and the sampled distribution matches the exact
  probabilities over 6,000 runs.
- **Multi-LoRA:** mixed batches of base and two adapters (with speculation
  on) match each one's reference output; the prefix cache never shares
  blocks across adapters.
- **GRPO:** the reward ranks real rhyme above blank verse and punishes both
  reward hacks the project actually ran into; training only moves the
  adapter.
- **Cluster logic:** rendezvous routing moves only ~1/N of keys on
  scale-out; autoscaler timing, cooldown and self-healing; every canary
  gate, fast-fail and promotion.
- **Cluster end-to-end** with real processes: serving, mid-stream failover,
  self-healing, automatic rollback, promotion.
- **HF compatibility:** logits match `transformers.LlamaForCausalLM` to within 1e-4.

## Repo map

```
forge/
  tokenizer.py, model.py, train.py, data.py, weights.py, quant.py
  engine/       block manager, paged attention, scheduler, sampler, engine loop
  server/       OpenAI-compatible API, engine thread, event bus, fault injection
  lab/          poetry (verse analysis), evals, lora, sft, grpo, merge, corrupt
  cluster/      gateway, pool, router, autoscaler, rollout, registry, metrics, loadgen
console/        engine console + cluster console (three.js vendored, no build step)
checkpoints/    main, draft, main_v1, main_rhymer, main_broken, adapters/{tempest,shrew,villain,rhymer,rhymer_v1,rhymer_v2}
lab/            leaderboard + eval reports
bench/          engine benchmarks + results
docs/           18 beginner docs (00-17), one per concept
scripts/        install check, Lab pipeline, console screenshot tools
tests/          the test suite
LOCAL_SETUP.md  step-by-step local guide
```

## Honest limitations

- The demo model is tiny and trained on 1 MB of Shakespeare, so it writes
  Shakespeare-flavoured nonsense. The systems are the point; doc 10 shows
  how to load real Llama-family weights.
- Paged attention uses PyTorch gathers, not a fused GPU kernel. The logic is
  real; the speed is not.
- CPU-only. No tensor parallelism, CUDA graphs or FP8.
- The cluster runs on one machine; replicas are processes, not separate
  hosts.
