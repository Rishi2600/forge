# 06. Continuous batching, chunked prefill and preemption

**In one sentence:** every single step, the scheduler rebuilds the batch,
letting new requests in and finished ones out immediately, so the model never
sits idle.

**Code:** `forge/engine/scheduler.py`, `forge/engine/engine.py` (`step`)

## Why batch at all?

Running the model on 1 token or on 30 tokens costs almost the same time,
because the expensive part is loading the weights, not the arithmetic on each
token. So processing many requests' tokens in one pass is nearly free extra
throughput. The benchmark in the README shows how big the effect is even on a
CPU.

## Static vs continuous batching

**Static batching** (old approach): collect 8 requests, run them together until
*all 8* finish, then take the next 8. A request that wants 10 tokens waits for
the one that wants 500. New arrivals wait for the whole batch.

**Continuous batching** (Orca, vLLM, Forge): the batch is rebuilt **every
step**. A request that finishes leaves right away; a new request joins at the
very next step. Look at the console's batch timeline: the coloured slices
start and stop at any column.

Analogy: a restaurant that seats a new guest the moment any chair frees up,
instead of waiting for a whole table to leave.

## What the scheduler decides each step

`Scheduler.schedule()` works under two limits:

1. **Token budget** (`max_batched_tokens`, 256 in the server): the total
   tokens fed into one forward pass. This keeps each step's time bounded.
2. **Memory**: free KV-cache blocks from the block manager.

The policy:

1. **Running requests first**, oldest first. A decoding request feeds 1 token
   (plus `k` draft tokens in speculative mode). A request still reading its
   prompt feeds as many prompt tokens as the budget allows.
2. **New requests next**, first come first served, while budget and memory
   last. Any matching prefix blocks are reused on admission.

## Prefill vs decode, and chunked prefill

- **Prefill** = reading the prompt. Many tokens per request in one go. Heavy,
  but very efficient per token.
- **Decode** = writing the answer. 1 token per request per step.

If a 2,000-token prompt arrived and were read in a single step, everyone
else's next token would wait for it. **Chunked prefill** caps how many prompt
tokens one request can feed per step (by the token budget), so long prompts
are read over several steps, interleaved with everyone else's decoding. In the
timeline, hatched slices are prefill chunks.

## Preemption: what happens when memory runs out

Decoding requests grow, and each new 16 tokens needs a new block. If none are
free:

1. The scheduler picks the **newest** running request as the victim.
2. The victim **frees all its blocks** and goes back to the *front* of the
   waiting queue. Its generated text is kept.
3. Later it's re-admitted and its keys and values are **recomputed** from its
   tokens. Prefix caching often makes that recompute almost free, because its
   own old full blocks may still be sitting in the evictable pool.

This is "preemption by recomputation", the same strategy vLLM defaults to.
The console flashes a lane red and shows `preempted xN` when it happens.
`tests/test_engine.py` has a config with only 14 blocks that forces lots of
preemption and checks the output is still token-for-token identical.

## The engine step, end to end

`LLMEngine.step()`:

1. `schedule()`: who runs, how many tokens each
2. (speculative mode) the draft model proposes tokens (doc 07)
3. build the flat batch: token ids, positions, cache slots for every new token
4. one forward pass of the main model through paged attention
5. for requests that finished reading their prompt: sample (or verify) the
   next token(s)
6. fingerprint newly-full blocks for prefix caching
7. stream new text out; finished requests free their memory
8. emit a `step` event (what the console draws)

## Go deeper

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (introduced iteration-level scheduling): https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., *Sarathi-Serve* (chunked prefill): https://arxiv.org/abs/2403.02310

## Check yourself

1. Why does the scheduler preempt the *newest* request rather than the oldest?
2. The token budget is 256. Ten requests are decoding (k=0) and one new
   request has a 1,000-token prompt. How many of its prompt tokens can be
   read this step?
