# 03. Training: teaching the model on a CPU

**In one sentence:** show the model text, measure how surprised it was by
each real next token, and nudge every weight to be a little less surprised
next time. Repeat about 1,000 times.

**Code:** `forge/train.py`, `forge/data.py`

## The loop

```
for each step:
    x, y = random windows of 256 tokens  (y is x shifted by one token)
    scores = model(x)
    loss   = cross_entropy(scores, y)    # how surprised were we?
    loss.backward()                      # which way should each weight move?
    optimizer.step()                     # move them a little
```

- **Cross-entropy loss** is the average of `-log(probability the model gave
  to the real next token)`. Guessing uniformly among 1,027 tokens gives a loss
  of ln(1027) = 6.93. A perfect model would score 0.
- **Backpropagation** (`loss.backward()`) works out, for every one of the
  4.8M weights, which direction would lower the loss.
- **AdamW** is the optimizer that takes those directions and actually moves
  the weights. It keeps a running average of past directions so steps are
  smooth. "W" means weight decay: a gentle pull towards zero that discourages
  extreme weights.
- **Learning-rate schedule**: a short warmup (ramp up over 100 steps so early
  chaotic gradients don't wreck the model), then a cosine curve that slowly
  lowers the step size so training settles down.

## Data preparation

Tiny Shakespeare is a play script. `data.py` splits it on blank lines into
speeches and puts `<|eos|>` after each one. So the model learns two things:
how Shakespeare sounds, **and when a speech ends**. That's why the engine's
requests usually finish with `finish_reason: "stop"` instead of always
running to `max_tokens`.

90% of tokens go to training; the last 10% are held out as **validation**
text the model never trains on. Validation loss is the honest score.

## Speed on this machine

The CPU supports AMX (special matrix hardware on recent Intel server chips),
so training uses **bf16** (16-bit) maths via `torch.autocast`:

| precision | main model speed |
|---|---|
| float32 | ~5,600 tokens/s |
| bf16 autocast | ~9,000 tokens/s |

## What actually happened: overfitting

Our first run of the main model:

| step | train loss | validation loss |
|---|---|---|
| 100 | 3.79 | 4.05 |
| 200 | 3.26 | 3.64 |
| 300 | 2.80 | 3.53 |
| 400 | 2.69 | **3.51** (best) |
| 500 | 2.21 | 3.64 (getting worse!) |

Training loss kept falling but validation loss turned around. This is
**overfitting**: 4.8M parameters vs only 414k training tokens, so the model
started memorising the training text instead of learning general patterns.
The giveaway: the 10x smaller draft model reached almost the same validation
loss (3.54).

Two fixes were applied:

1. **Keep the best checkpoint.** `train.py` saves only when validation loss
   improves, so a late overfit never overwrites the good model.
2. **Dropout** (`--dropout 0.2`): during training, randomly zero 20% of the
   activations in every layer. The model can't rely on any single pathway, so
   memorising gets harder. At inference time dropout is switched off
   (`model.eval()`).

The retrain with dropout 0.2:

| step | train loss | validation loss |
|---|---|---|
| 200 | 3.46 | 3.70 |
| 400 | 3.03 | 3.47 |
| 600 | 2.74 | **3.42** (best, now `checkpoints/main`) |
| 800 | 2.61 | 3.42 |
| 1000 | 2.29 | 3.46 (overfitting again, stopped) |

Dropout bought about 0.1 of validation loss (perplexity 33.6 down to 30.5) and
delayed overfitting. The pre-dropout model is kept in `checkpoints/main_v1/`
so you can compare them.

The real long-term fix is **more data**. On Colab you could train the same
code on TinyStories or more of Shakespeare's works.

## Try it

```bash
# ~15 minutes on 2 CPU cores
python -m forge.train --preset main --minutes 15 --bf16 --dropout 0.2 --out checkpoints/my_main
# a 2-minute toy run to watch the loss drop
python -m forge.train --preset test --minutes 2 --out /tmp/toy
```

## Go deeper

- nanoGPT, the classic minimal training codebase: https://github.com/karpathy/nanoGPT
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (AdamW): https://arxiv.org/abs/1711.05101
- Srivastava et al., *Dropout*: https://jmlr.org/papers/v15/srivastava14a.html

## Check yourself

1. A model has validation loss 3.5. Roughly how many tokens is it "choosing
   between" on average? (Hint: e to the power of the loss.)
2. Why do we pick the checkpoint with the best *validation* loss rather than
   the lowest *training* loss?
