# 04. Sampling: choosing the next token

**In one sentence:** the model gives a score to every token; sampling decides
which one we actually take.

**Code:** `forge/engine/sampler.py`

## From scores to probabilities

The model's raw scores ("logits") can be any numbers. **Softmax** turns them
into probabilities that add up to 1: bigger score means bigger share.

## The knobs (same names as the OpenAI API)

| knob | what it does | when to use |
|---|---|---|
| `temperature=0` | **greedy**: always take the top token | deterministic answers, tests |
| `temperature<1` | sharpen the distribution: safer, more repetitive | factual tasks |
| `temperature>1` | flatten it: more surprising, more mistakes | brainstorming |
| `top_k=40` | only the 40 highest-scoring tokens are allowed | cut off the long tail of junk |
| `top_p=0.9` | keep the smallest set of tokens whose probabilities add up to 90% ("nucleus") | adapts: few options when the model is sure, many when it isn't |
| `seed=7` | fixes the random choices | reproducible outputs |

Temperature works by dividing every score before softmax. Dividing by 0.5
doubles the gaps between scores, so the favourite wins more often.

## A detail that matters for speculative decoding

`probs_from_logits` returns a full probability distribution even for greedy
decoding (all the probability on the top token). That lets the speculative
decoding maths (doc 07) treat greedy and sampled requests the same way.

## Reproducibility across batching

Every request owns its own random generator (`Sequence.generator`), seeded
from `seed`. So a request gets the same tokens whether it runs alone or in a
batch of 30, with any memory layout. `tests/test_engine.py::test_seeded_sampling_is_reproducible`
checks exactly that.

## Try it

```bash
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO:\n","max_tokens":60,"temperature":0}'
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO:\n","max_tokens":60,"temperature":1.3,"top_p":0.95}'
```

## Go deeper

- Holtzman et al., *The Curious Case of Neural Text Degeneration* (introduced top-p): https://arxiv.org/abs/1904.09751

## Check yourself

1. With `temperature=0`, does `top_p` change anything? Why or why not?
2. Why does greedy decoding of a small model often get stuck repeating the
   same phrase?
