# 00. The big picture

Start here. This page explains what Forge is, in plain words, and how its
pieces fit together. Every later doc zooms into one piece.

## What a language model actually does

A language model does one thing: **given some text, it scores every possible
next token**. A *token* is a chunk of text, like `" the"`, `"ing"` or `"\n"`.

To write a whole answer, you repeat that one trick:

```
"ROMEO:\n"            -> model picks "But"
"ROMEO:\nBut"         -> model picks " soft"
"ROMEO:\nBut soft"    -> model picks ","
...                   -> until it picks the special "end" token
```

That loop is called **decoding**, or **generation**.

## Training vs inference

| | Training | Inference |
|---|---|---|
| What happens | show the model text, nudge its numbers so its guesses improve | use the finished model to answer requests |
| How often | once (expensive, done ahead of time) | every time anyone asks anything |
| Forge code | `forge/train.py` | `forge/engine/` |

Most of the real-world cost of AI is inference. Millions of people are asking
at the same time, so the question becomes: **how do you serve as many
requests as possible, as fast as possible, from the same model?** That is
what an *inference engine* is for. [vLLM](https://github.com/vllm-project/vllm)
is the famous open-source one. Forge is a small one, built from scratch so
every piece is visible.

## The pieces, in the order a request meets them

```
             you send "ROMEO:\n"
                     |
          +----------v-----------+
          |  OpenAI-style server |  forge/server/      (docs/09)
          +----------+-----------+
                     |
          +----------v-----------+
          |      tokenizer       |  forge/tokenizer.py (docs/01)
          | text -> token ids    |
          +----------+-----------+
                     |
          +----------v-----------+         +-------------------+
          |      scheduler       |<------->|   block manager   |
          | who runs this step?  |         | KV-cache memory   |
          | (continuous batching)|         | (paged + prefix   |
          +----------+-----------+         |  caching)         |
                     |  docs/06            +-------------------+
          +----------v-----------+                docs/05
          |   engine step        |  forge/engine/engine.py
          |  [draft model guess] |  (speculative decoding, docs/07)
          |  main model forward  |  forge/model.py (docs/02)
          |  paged attention     |  forge/engine/attention.py (docs/05)
          |  sampling            |  forge/engine/sampler.py (docs/04)
          +----------+-----------+
                     |
           new tokens stream back to you, and to the live console
```

## One request's journey, step by step

1. **Arrive.** The server receives `{"prompt": "ROMEO:\n"}` and hands it to the
   engine thread.
2. **Tokenize.** `"ROMEO:\n"` becomes `[ROMEO, :, \n]` as numbers.
3. **Wait in line.** The request joins the scheduler's waiting queue.
4. **Get admitted.** In the next step, the scheduler checks two budgets: are
   there enough free memory blocks, and is there room in this step's token
   budget? If so, the request becomes *running*. If another request already
   started with the same text, the matching memory blocks are reused
   (prefix caching).
5. **Prefill.** The model reads the whole prompt in one pass. It stores a
   compact "note" (key + value vectors) for every token in the KV cache, so it
   never has to re-read them.
6. **Decode.** Every step after that, the model looks at only the newest
   token. It uses the notes for everything before it and produces the next
   token. Many requests share each step: that is continuous batching.
7. **Speculate (optional).** A tiny draft model guesses several tokens ahead,
   and the main model checks all the guesses at once.
8. **Finish.** When the model emits the end token or hits `max_tokens`, the
   request leaves. Its memory blocks are freed, but the full ones are kept
   around in case a future request starts with the same text.

## Why "from scratch" matters

Each technique here is a real one used in production engines:

| Technique | What it buys | Forge doc |
|---|---|---|
| KV cache | no re-reading old tokens: decoding gets much faster | 05 |
| Paged attention | memory handed out in small pages: many more requests fit | 05 |
| Prefix caching | shared prompt beginnings computed once | 05 |
| Continuous batching | the model never idles waiting for a whole batch | 06 |
| Chunked prefill | one huge prompt can't freeze everyone else | 06 |
| Speculative decoding | several tokens per step when a cheap guess is right | 07 |
| Quantization | weights 4x smaller | 08 |

The demo model is tiny (4.8M parameters, trained in about 15 minutes on a
laptop-class CPU), so it writes Shakespeare-flavoured nonsense. The point is
the **engine**. Doc 10 explains how to point the same engine at real
Llama-family weights.

## Beyond one engine: the Lab and the Cluster

Forge grew into a small version of the whole lifecycle real AI teams run:

```
   TRAIN            EVALUATE           IMPROVE                 SERVE                   OPERATE
 forge/train.py -> forge/lab/evals -> forge/lab/sft (LoRA)  -> forge/engine         -> forge/cluster
 (docs 01-03)      (doc 11)           forge/lab/grpo (RL)     multi-LoRA serving      routing, failover,
                                      (docs 12, 14)           (docs 04-10, 13)        autoscaling, canary
                                                                                      rollouts (docs 15-17)
```

- **The Lab** measures model versions (evals), teaches new voices cheaply
  (LoRA adapters), and teaches new behaviour from a reward (GRPO rhyme
  training).
- **The Cluster** runs many engine replicas behind one gateway, routes each
  request to the replica most likely to have its prompt cached, survives
  crashes mid-answer, scales with traffic, and deploys new versions
  gradually. It rolls back automatically when errors, latency or the Lab's
  own quality score get worse.

| Doc | Topic |
|---|---|
| 11 | Evals: a report card for every model version |
| 12 | LoRA: fine-tuning with 5% of the parameters |
| 13 | Multi-LoRA serving: many fine-tunes in one batch |
| 14 | RL with GRPO: teaching the model to rhyme (and two reward hacks) |
| 15 | Cluster: gateway, replicas, routing, failover |
| 16 | Autoscaling |
| 17 | Canary rollouts with eval gates and automatic rollback |

## Check yourself

1. Why does generating a 100-token answer need (at least) 100 passes through
   the model, but reading a 100-token prompt needs only one?
2. If an engine served requests strictly one at a time, what would most of the
   computer's capacity be doing?
