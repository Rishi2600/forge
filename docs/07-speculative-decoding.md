# 07. Speculative decoding: guess fast, check in one pass

**In one sentence:** a tiny draft model guesses the next few tokens, the big
model checks all of them in a single pass, and every correct guess is a token
you got for free, without changing what the big model would have said.

**Code:** `forge/engine/engine.py` (`_propose`, `_verify`) &nbsp;
**Tests:** `tests/test_speculative.py`

## Why it can work

Decoding is slow because each step produces only one token per request, and
each step must load all the model's weights. But a forward pass over **5**
tokens costs about the same as over **1** (doc 06). So if we already *knew*
the next 4 tokens, we could check them all at once.

We don't know them, but a much smaller model can **guess**. Many tokens are
easy: the second half of a word, punctuation, `"the"` after `"of"`.

## The steps (k = 4)

1. **Draft:** the draft model (0.5M params) generates 4 tokens one by one:
   `d1 d2 d3 d4`. Cheap, because the draft is tiny.
2. **Verify:** the main model runs **once** over `[last, d1, d2, d3, d4]`. That
   gives its own probabilities at each of the 5 positions.
3. **Accept/reject**, left to right. Keep `d1` if the main model agrees, then
   `d2`, and so on. At the first disagreement, throw that guess and everything
   after it away, and use the main model's own token there instead.
4. If all 4 were accepted, the last position gives one **bonus** token.

So each step yields between 1 and k+1 tokens. In the console's spec panel:
green chips accepted, red chips rejected, dashed chip the main model's own
token.

## "Agree" precisely: speculative sampling

For greedy decoding, "agree" just means "the main model's top token is the
same". For sampling at a temperature, there's a neat trick (Leviathan et al.,
Chen et al.). Let `p` be the main model's probabilities and `q` the draft's:

- Accept guess `d` with probability `min(1, p(d) / q(d))`.
- On rejection, sample a replacement from `max(0, p - q)`, renormalised.

This produces **exactly the main model's distribution**. Not approximately:
exactly. `test_spec_sampling_preserves_distribution` checks it on a tiny
12-token vocabulary, comparing 6,000 samples of the first two output tokens
against the true probabilities.

## The KV-cache bookkeeping (the tricky part)

- The draft model has its **own** KV cache, but it uses the **same block
  tables** as the main model, because both store token `i` at position `i`.
  The scheduler reserves room for `k` extra tokens per decoding request.
- The main model writes K/V for all 5 positions during verification. If only
  2 guesses are accepted, the K/V for the rejected ones is simply treated as
  garbage: `num_computed` only advances past accepted tokens, and the slots
  get overwritten later.
- The draft cache may lag one token behind (after a full accept, the draft
  never saw `d4`). `draft_computed` tracks this, and the next proposal round
  first feeds the missing tokens ("catch up").

Speculation never changes the output, only the speed. So even if the draft
cache were stale (say, right after turning speculation on mid-flight), the
result would still be correct, just with more rejections.

## When it helps, and when it doesn't

The speedup depends on (a) how often the draft guesses right, and (b) how
cheap the draft is compared to the main model.

On a GPU with a 70B main model and a 1B draft, 2 to 3x speedups are common.
Forge's measurements (`bench/results.md`, one request):

| k | draft accepted | tokens per main-model pass | speed on this CPU |
|---|---|---|---|
| off | - | 1.00 | 1.00x |
| 2 | 57% | 2.13 | **1.20x** |
| 4 | 38% | 2.51 | 1.00x |
| 6 | 32% | 2.90 | 0.74x |

Each main-model pass really does yield 2 to 3 tokens. But here the draft is
only 10x smaller, and on a CPU with tiny models a pass costs mostly *fixed
overhead* (Python, launching small operations) rather than arithmetic, so a
draft pass costs nearly as much as a main pass. With k=6 we run 6 draft
passes to save about 2 main passes, which is a loss. That's why the server
defaults to k=2.

On a GPU serving a 70B model with a 1B draft, a main pass is roughly 50x more
expensive than a draft pass, and the same mechanism gives 2 to 3x. The lesson
is that speculation pays when **(draft cost / main cost)** is small and
**acceptance** is high.

## Go deeper

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*: https://arxiv.org/abs/2211.17192
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*: https://arxiv.org/abs/2302.01318

## Check yourself

1. With k=4 and a 60% chance that each guess is accepted (independently), what
   is the expected number of tokens per step? (Count the replacement/bonus
   token too.)
2. Why must the draft model use the same tokenizer as the main model?
