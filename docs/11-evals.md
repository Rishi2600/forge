# 11. Evals: a report card for every model version

**In one sentence:** before you can make a model better, or safely deploy a
new one, you need an automatic, repeatable way to measure "better". That's an
eval suite.

**Code:** `forge/lab/poetry.py` (verse analysis), `forge/lab/evals.py` (the suite)
&nbsp; **Output:** `lab/leaderboard.md`, `lab/reports/*.json`

## Why evals matter

Training loss only tells you how well the model predicts the *training
text*. It says nothing about whether answers are any good: whether they
loop, never stop, or (for us) rhyme. Real labs run large eval suites on every
checkpoint, and production teams refuse to ship versions that score worse.
Forge does both: the Lab ranks versions, and the Cluster (doc 17) uses the
same score to block bad deployments.

## How one eval run works

1. Pick a **fixed** set of prompts (48 speaker headers from held-out text)
   with **fixed seeds**, so two runs are comparable and differences come from
   the model, not luck.
2. Generate an answer for each, batched through Forge's own engine (about 6
   seconds for all 48).
3. Score every answer, then average.

## The metrics

| metric | what it measures | good |
|---|---|---|
| `val_ppl` | perplexity on held-out Shakespeare: how "surprised" the model is by real text | lower |
| `voice_ppl` | same, but on held-out speeches of an adapter's own characters (doc 12) | lower |
| `rhyme_rate` | share of lines whose last word rhymes with one of the two lines before | higher |
| `meter_rate` | share of lines with 8 to 12 syllables (iambic pentameter has 10) | higher |
| `distinct3` | unique word-triples / all word-triples; low means the model is looping | close to 1 |
| `sound_variety` | unique line-ending sounds / lines; low means every line rhymes on the same sound | higher |
| `stop_rate` | share of answers that ended on their own instead of hitting `max_tokens` | higher |
| `quality` | one combined score: 0.30 distinct3 + 0.25 stop + 0.25 meter + 0.20 rhyme | higher |

**Rhyme and syllables** come from the CMU Pronouncing Dictionary (the
`pronouncing` package): "night" ends in the sound `AY1 T`, as does "light", so
they rhyme. Words the dictionary doesn't know, like Shakespeare's "deliver'd",
fall back to spelling rules. A word never rhymes with itself.

**Why `quality` weighs fluency more than rhyme:** a model that rhymes but
loops or never stops is broken. Rhyme is the bonus, not the foundation.

## What our evals found

- Real Shakespeare in our data rhymes only **0.7%** of the time: most of these
  plays are blank verse. So rhyming is a genuinely new behaviour for RL to
  teach (doc 14), not something the model can copy.
- The first RL-tuned model rhymed 92% of the time, but `sound_variety`
  exposed that it did so by ending almost every line in "-ee" (doc 14). That
  metric exists because of that failure: every bug you find should become an
  eval.
- The corrupted model (`forge/lab/corrupt.py`) has quality **0.33** vs the
  base model's **0.68**. It writes gibberish but never errors and stays fast,
  which is exactly the failure only a quality gate catches (doc 17).

## Try it

```bash
make eval                                   # base model
python -m forge.lab.evals --model checkpoints/main --adapter checkpoints/adapters/tempest --name tempest
cat lab/leaderboard.md
```

## Go deeper

- Hugging Face, *Evaluating LLMs* (overview of eval types): https://huggingface.co/docs/evaluate/index
- The CMU Pronouncing Dictionary: http://www.speech.cs.cmu.edu/cgi-bin/cmudict

## Check yourself

1. Why must eval prompts and seeds be fixed between runs?
2. A new version has better `rhyme_rate` but `stop_rate` dropped from 0.8 to
   0.2. Would you ship it? What is probably happening in its answers?
