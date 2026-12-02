# Forge benchmark results

Main model 4.8M params, draft 0.51M params, 2 CPU threads. Tiny models on a CPU are dominated by fixed per-step overhead, so read these as trends, not absolute numbers.

## 1. KV cache (one request, greedy)

| method | tokens/s |
|---|---|
| naive: recompute the whole text for every new token | 136.0 |
| engine: paged KV cache | 422.2 |

Speedup **3.1x**, identical output: **True**.

## 2. Continuous batching

| concurrent requests | one-at-a-time tok/s | batched tok/s | speedup |
|---|---|---|---|
| 1 | 419 | 431 | 1.0x |
| 4 | 392 | 1063 | 2.7x |
| 16 | 409 | 1882 | 4.6x |
| 32 | 399 | 2331 | 5.8x |
| 64 | 381 | 2613 | 6.9x |

## 3. Prefix caching (15 requests sharing a 240-token preamble)

| prefix caching | prompt tokens computed | mean time to first token | total time |
|---|---|---|---|
| off | 3941 | 161 ms | 0.37 s |
| on | 341 | 15 ms | 0.12 s |

Time to first token improves **10.8x**.

## 4. Speculative decoding (one request)

| temperature | draft tokens k | tokens/s | speedup (this CPU) | draft accepted | tokens per main-model pass |
|---|---|---|---|---|---|
| 0.0 | off | 426.3 | 1.00x | 0% | 1.00 |
| 0.0 | 2 | 499.3 | 1.17x | 53% | 2.05 |
| 0.0 | 3 | 435.3 | 1.02x | 38% | 2.13 |
| 0.0 | 4 | 405.9 | 0.95x | 32% | 2.27 |
| 0.0 | 6 | 346.6 | 0.81x | 22% | 2.31 |
| 0.8 | off | 427.7 | 1.00x | 0% | 1.00 |
| 0.8 | 2 | 511.9 | 1.20x | 57% | 2.13 |
| 0.8 | 3 | 458.0 | 1.07x | 45% | 2.33 |
| 0.8 | 4 | 429.8 | 1.00x | 38% | 2.51 |
| 0.8 | 6 | 317.0 | 0.74x | 32% | 2.90 |

## 5. Int8 weight quantization

| | weights | validation perplexity | tokens/s |
|---|---|---|---|
| float32 | 18.3 MB | 25.30 | 449.9 |
| int8 | 5.4 MB | 25.30 | 299.9 |

**3.4x smaller** (the embedding/LM-head table stays float32).
