# 05. The KV cache, paged attention and prefix caching

**In one sentence:** save every token's keys and values so they're never
recomputed, store them in small fixed-size pages so memory isn't wasted, and
share pages between requests that start with the same text.

**Code:** `forge/engine/block_manager.py`, `forge/engine/attention.py`

## Step 1: the KV cache

From doc 02: attention needs the keys and values of *all* earlier tokens, and
those never change once computed. Without a cache, generating token 100 means
re-running the model over tokens 1 to 99 again. That's what
`Transformer.generate_naive` does on purpose, as our baseline.

With a cache, each new step feeds only **one** new token. Its K and V get
saved, and attention reads the rest from memory. The benchmark (README)
measures the difference.

Cost: memory. Our main model stores 6 layers x 2 (K and V) x 2 heads x 32
numbers = **768 numbers per token** (3 KB in float32). For Llama 3 8B it's
about 128 KB per token, so a single 8,000-token conversation needs about 1 GB.
**Managing this memory well is most of what an inference engine does.**

## Step 2: why "paged"?

The naive approach reserves, for every request, enough cache for the longest
answer it *might* produce. Most requests stop early, so most of that memory
sits empty. The vLLM paper measured 60 to 80% of KV memory wasted this way in
older systems.

**Paged attention** borrows an idea from how operating systems manage RAM:

- Memory is split into **blocks** of 16 token slots each (192 blocks in the
  demo server).
- A request receives blocks **one at a time, as it grows**.
- Its **block table** lists which blocks it owns, in order. They can be
  anywhere in memory: `[7, 2, 40]` means tokens 0-15 are in block 7, tokens
  16-31 in block 2, and so on.

To find token number `pos` of a request:

```
slot = block_table[pos // block_size] * block_size + pos % block_size
```

(`slots_for` in `attention.py`.) At most one partly-filled block per request
is ever wasted.

Analogy: a parking garage where your car can go in any free space, and a
ticket (the block table) remembers where your cars are, instead of
reserving a whole row for you in case you bring 50 cars.

## Step 3: attention over pages

Each engine step, every scheduled request's new tokens are glued into one flat
batch. Inside every attention layer, `AttnContext.attend`:

1. **writes** the new tokens' K and V into their slots (`index_copy_`)
2. **gathers** each request's full list of slots from its block table
3. runs causal attention for that request's new queries

Requests feeding one token (decoding) are padded together into a single
attention call. Requests feeding many tokens (reading a prompt, or
verification in speculative decoding) are run one by one with a causal mask.
Production engines do steps 2 and 3 inside a custom GPU kernel. Forge does
them with PyTorch indexing so you can read the logic.

## Step 4: prefix caching

Lots of requests start the same way: a system prompt, a shared document, the
same few-shot examples. Why compute those keys and values again?

- When a block is **completely full**, it can never change. Forge gives it a
  fingerprint: `hash(previous block's fingerprint, the 16 tokens in this
  block)`. Chaining the previous fingerprint in means a block only matches if
  *everything before it* matches too.
- When a new request arrives, `match_prefix` walks its prompt block by block.
  For every fingerprint that already exists, it points the block table at the
  existing block and raises its **reference count**. Those tokens are skipped
  entirely.
- When a request finishes, blocks with a fingerprint aren't wiped. They move
  to an **evictable** pool (least-recently-used order) and can be revived for
  free. They're only overwritten when memory is actually needed.

In the console: **cream** blocks are shared by several running requests;
**teal** blocks are cached leftovers waiting to be reused.

One subtle rule: a request always computes at least its last prompt token,
even if everything matched. The model must run on that token to produce
scores for the first new token.

## Try it

```bash
python -m forge.server --model checkpoints/main --draft checkpoints/draft
# open http://127.0.0.1:8000, press "Send traffic" with "shared prefix" on,
# and watch the cream blocks and the "prefix cache" panel
```

## Go deeper

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (the vLLM paper): https://arxiv.org/abs/2309.06180
- vLLM source: https://github.com/vllm-project/vllm
- nano-vllm, a compact readable re-implementation: https://github.com/GeeeekExplorer/nano-vllm

## Check yourself

1. With block size 16, a request has 37 tokens. How many blocks does it hold,
   and how many slots are empty?
2. Two requests share the first 40 tokens exactly. With block size 16, how
   many blocks can they share, and why not 2.5?
