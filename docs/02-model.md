# 02. The model: a small Llama-style transformer

**In one sentence:** the model turns a list of token ids into a score for
every possible next token, by passing vectors through a stack of identical
layers.

**Code:** `forge/model.py` &nbsp; Same architecture family as Meta's Llama,
with the same parameter names, so real Llama weights load (doc 10).

## The shape of our model

| setting | main model | draft model |
|---|---|---|
| parameters | 4.8M | 0.5M |
| layers | 6 | 2 |
| vector size (`dim`) | 256 | 128 |
| query heads / key-value heads | 8 / 2 | 4 / 1 |
| vocabulary | 1,027 | 1,027 (must match) |

For scale: Llama 3 8B has 32 layers, dim 4096, 32 query heads and 8 KV heads.
Same design, about 1,700x bigger.

## The pipeline

```
token ids --> embedding --> [ layer ] x 6 --> final norm --> LM head --> scores (logits)
                              |
                              |  each layer:
                              |   x = x + Attention(RMSNorm(x))   "look at other tokens"
                              |   x = x + MLP(RMSNorm(x))         "think about this token"
```

### Embedding: id to vector
Each token id is looked up in a table and becomes a list of 256 numbers. The
model learns where to put each token so that similar tokens end up close
together. (`Transformer.embed_tokens`)

### Attention: tokens looking at each other
This is the heart of a transformer. For every token, the model makes three
vectors:

- **Query (Q)**: "what am I looking for?"
- **Key (K)**: "what do I contain?"
- **Value (V)**: "what will I hand over if you pick me?"

Each token compares its query with the keys of all **earlier** tokens. It
can't see the future: that's the "causal" rule. It then takes a weighted
mix of their values. Analogy: in a meeting, you (query) glance at everyone's
name badge (key), and listen most to the people most relevant to you
(value).

**Multi-head:** this happens in 8 parallel "heads", so different heads can
track different things (grammar, who is speaking, rhyme...).

**Why this matters for inference:** the keys and values of old tokens never
change. So an engine can save them (the **KV cache**) instead of recomputing
them every step. Docs 05 and 06 are all about managing that cache.

### Grouped-query attention (GQA)
Our model has 8 query heads but only 2 key/value heads, so groups of 4 query
heads share one K/V head. Quality stays almost the same, but **the KV cache is
4x smaller**, which lets the engine fit 4x more tokens in memory.
(`n_kv_heads` in `ModelConfig`; `enable_gqa=True` in the attention calls.)

### RoPE: where is each token?
Attention by itself has no sense of order: "dog bites man" and "man bites
dog" would look identical. **Rotary position embeddings** fix that by rotating
each query and key vector by an angle that depends on the token's position.
When two tokens compare, only the *difference* in their angles matters, so
the model naturally sees relative distance. (`RotaryEmbedding.rotate`)

### RMSNorm: keep numbers well-behaved
Before attention and before the MLP, each vector is rescaled so its typical
size is about 1. Without this, numbers can drift huge or tiny as they pass
through many layers, and training becomes unstable. (`RMSNorm`)

### SwiGLU MLP: per-token thinking
A small two-path network applied to each token on its own:
`down( silu(gate(x)) * up(x) )`. The `gate` path decides how much of the
`up` path gets through. This is where much of the model's "knowledge" lives.
(`MLP`)

### Residual connections
Notice `x = x + ...`: each layer *adds* its contribution to the running
vector instead of replacing it. Information can flow straight through, which
makes deep networks trainable.

### LM head: vector to scores
The final vector is multiplied by the embedding table again ("tied
weights"), giving one score per vocabulary token. Higher score = the model
thinks that token is more likely next. Doc 04 turns scores into a choice.

## Two modes in one class

`Transformer.forward` runs in two ways:

- **Training/reference mode** `[batch, time]`: full causal attention over
  whole sequences. Used by `train.py` and by `generate_naive()`, the
  deliberately slow baseline that recomputes everything for every token.
- **Engine mode** (an `AttnContext` is passed in): a flat list of tokens from
  many different requests, with attention reading and writing the paged KV
  cache. Same weights, same maths, very different bookkeeping.

The tests in `tests/test_engine.py` prove both modes give identical results.

## Go deeper

- *The Illustrated Transformer* (best visual intro): https://jalammar.github.io/illustrated-transformer/
- Karpathy, *Let's build GPT from scratch* (video): https://www.youtube.com/watch?v=kCc8FmEb1nY
- Vaswani et al., *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Touvron et al., *LLaMA*: https://arxiv.org/abs/2302.13971
- RoPE (RoFormer): https://arxiv.org/abs/2104.09864
- GQA: https://arxiv.org/abs/2305.13245
- RMSNorm: https://arxiv.org/abs/1910.07467 &nbsp; SwiGLU: https://arxiv.org/abs/2002.05202

## Check yourself

1. Our model has 6 layers, 2 KV heads and head size 32. How many numbers does
   the KV cache store per token? (Hint: keys *and* values, for every layer.)
2. Why is it safe to cache keys and values of old tokens, but not their
   queries?
