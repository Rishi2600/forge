# 12. LoRA: fine-tuning with 5% of the parameters

**In one sentence:** instead of changing all of a model's weights to teach it
something new, freeze them and learn a small "correction" made of two thin
matrices per layer.

**Code:** `forge/lab/lora.py`, `forge/lab/sft.py` &nbsp; **Tests:** `tests/test_lora.py`

## The idea

A projection layer computes `y = W x`, where `W` is, say, 256 x 768 (about
197k numbers). Full fine-tuning changes all of them. LoRA (Low-Rank
Adaptation) keeps `W` frozen and adds:

```
y = W x + B (A x) * (alpha / r)
```

`A` is `r x 768` and `B` is `256 x r`, with a small rank `r` (8 here), so the
correction has `8 x (256 + 768)`, about 8k numbers. Across all 7 projections
in all 6 blocks, a Forge adapter is **227k parameters (4.5% of the model)**,
saved in a ~0.9 MB file.

`B` starts at **zero**, so a fresh adapter changes nothing until trained
(`test_fresh_adapter_changes_nothing`).

Analogy: instead of rewriting a textbook, you write a thin booklet of
corrections that sits next to it. You can keep several booklets for
different courses and swap them in instantly.

## Why it's useful

- **Cheap to train:** gradients only for the small matrices.
- **Cheap to store:** one base model plus many tiny adapters.
- **Cheap to serve:** many adapters can share one base model in the same batch
  (doc 13).
- **Mergeable:** `W + B A * scale` folds an adapter permanently into the
  weights (`merge_adapter`), giving a normal model with no extra cost.

## Our experiment, and what it taught us

First attempt: adapters for Romeo/Juliet, Richard III and Petruchio. They
barely helped, because **the base model had already read all those
speeches** during training. There was little new to learn.

So the adapters were redesigned around text the base model **never saw**. Our
base trained on the first 90% of the corpus, and the last 10% is mostly *The
Tempest* and *The Taming of the Shrew*:

| adapter | characters | base model saw them? | held-out perplexity: base -> adapter |
|---|---|---|---|
| **tempest** | Prospero, Miranda, Ariel, ... | never | **52.1 -> 23.8** (2.2x better) |
| **shrew** | Petruchio, Katharina | mostly not | 29.6 -> 24.1 |
| **villain** (control) | Richard III | yes, fully | 12.4 -> 11.8 |

(These are the training-time held-out numbers; the leaderboard's eval
measures over more text windows, so it reports e.g. 24.7 for tempest.)

That's the core lesson of fine-tuning: **adaptation pays off for knowledge
or style the base model lacks.** Re-teaching what it already knows gains
little, which is why "villain" is kept as the control.

"Held-out" matters: 15% of each character group's speeches are never trained
on, and the adapter checkpoint with the best held-out score is kept. Without
that, a 227k-parameter adapter on ~12k tokens would just memorise.

## Try it

```bash
python -m forge.lab.sft --name tempest            # ~2 minutes on CPU
python -m forge.lab.sft --name mine --speakers "LEONTES,PAULINA"
make serve   # adapters in checkpoints/adapters/ are loaded automatically
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"forge-shakespeare:tempest","prompt":"PROSPERO:\n","max_tokens":60}'
```

## Go deeper

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA* (LoRA on a 4-bit base model): https://arxiv.org/abs/2305.14314

## Check yourself

1. For a 4096 x 4096 projection, how many parameters does a rank-16 LoRA add,
   and what fraction of the original is that?
2. Why initialise `B` to zero rather than `A`?
