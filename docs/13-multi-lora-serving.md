# 13. Multi-LoRA serving: many fine-tunes, one batch

**In one sentence:** the engine keeps one base model in memory and serves
requests for different adapters **in the same forward pass**, each row of the
batch getting its own adapter's correction.

**Code:** `forge/lab/lora.py` (`LoRALinear.routes`), `forge/engine/engine.py` (`_forward`)

## Why

A company might host thousands of customer fine-tunes. Loading thousands of
full models is impossible, and running each adapter's requests in separate
batches wastes the GPU. Systems like S-LoRA and Punica batch them together,
and vLLM selects adapters by name exactly like Forge does.

## How it works

1. Each `LoRALinear` layer can hold **many** adapters (one `A`, `B` pair each).
2. Before a forward pass, the engine groups the flat batch's rows by adapter:
   `routes = [("tempest", rows 0-37), ("shrew", rows 52-60)]`.
3. Every layer computes the shared base output once for all rows, then adds
   each adapter's correction only to its own rows:

```
out = W x                       # one big matmul for everyone
out[rows_a] += (x[rows_a] A_a) B_a * s_a
out[rows_b] += (x[rows_b] A_b) B_b * s_b
```

Rows without an adapter just get the base model.

## The subtle bug this avoids: prefix caching across adapters

The same prompt produces **different keys and values** under different
adapters, because the adapter changes the q/k/v projections. If prefix
caching (doc 05) fingerprinted blocks only by their tokens, a `tempest`
request could reuse KV blocks computed by the base model and silently produce
wrong output.

So the adapter name **salts** the fingerprint chain: `hash(("adapter",
name))` starts the chain. Same adapter + same prompt shares blocks; different
adapters never do. `test_prefix_cache_is_isolated_per_adapter` checks both
directions.

## Speculative decoding still works

The draft model has no adapter, so it guesses with the base model's style and
acceptance drops a little. Verification uses the main model **with** the
adapter, so output stays exactly the adapter model's output (tested with
mixed adapters and `spec_k=3`).

## Using it

```bash
python -m forge.server --model checkpoints/main --adapters-dir checkpoints/adapters
curl localhost:8000/v1/models     # lists forge-shakespeare and forge-shakespeare:<adapter>
```

Pick an adapter with the OpenAI `model` field: `"forge-shakespeare:tempest"`
or just `"tempest"`. The console tags those requests `lora:tempest`.

## Go deeper

- Sheng et al., *S-LoRA: Serving Thousands of Concurrent LoRA Adapters*: https://arxiv.org/abs/2311.03285
- Chen et al., *Punica: Multi-Tenant LoRA Serving*: https://arxiv.org/abs/2310.18547

## Check yourself

1. Why is it cheaper to compute `(x A) B` than to first build `B A` and
   multiply `x` by it, when serving?
2. Two requests have identical prompts, one on `shrew` and one on the base
   model. How many KV blocks can they share, and why?
