# 14. RL with GRPO: teaching the model to rhyme

**In one sentence:** let the model try many answers, score them with a
reward, and nudge it towards the answers that beat their siblings, with no
human-written examples at all.

**Code:** `forge/lab/grpo.py` &nbsp; **Tests:** `tests/test_grpo.py`

## Why RL, when we have SFT?

Supervised fine-tuning (doc 12) needs examples of the behaviour you want.
We have almost none: the corpus rhymes 0.7% of the time. But we can easily
**check** whether a line rhymes. When checking is easy and examples are
scarce, reinforcement learning shines. That's why RL is used to teach maths
and coding (answers can be checked) and DeepSeek-R1 was trained with GRPO.

## GRPO in four steps

For each training step:

1. **Rollouts:** take 8 prompts and sample a **group** of 12 answers for each
   (96 in total), at temperature 1 so the group is varied. Forge's own
   engine generates them, exactly as real RL pipelines use vLLM.
2. **Reward:** score each answer with code (below).
3. **Group-relative advantage:** `(reward - group mean) / group std`. An
   answer only counts as good if it beats *the other answers to the same
   prompt*. No separate "critic" network is needed: the group is the baseline.
4. **Update:** make above-average answers more likely and below-average ones
   less likely, with two safety belts:
   - **clipping** (as in PPO): don't move too far on one batch
   - **KL penalty**: a pull towards the original model, so it keeps writing
     English instead of drifting to whatever games the reward

The policy is a LoRA adapter (`rhymer`), so the "original model" for the KL
penalty is the same network with the adapter switched off. No second copy is
needed.

## The reward, and the hacks it had to survive

| part | weight |
|---|---|
| rhyme (exact rhyme with one of the 2 previous lines; new end word; one couplet per sound) | +1.0 per line |
| lines beyond 2 ending on the same sound | -0.6 each (per line) |
| near-rhyme (same last stressed vowel) | +0.3 per line |
| meter, variety, ending properly | +0.3, +0.2, +0.1 (scaled by coverage) |
| repeated lines, stub lines (< 5 syllables) | -0.5 each |

**Reward hacking** is when a model finds a way to score points without doing
what you meant. Forge hit **four** real cases, found in different ways:

1. **`me / thee / be / see`** (found by a unit test, before training).
   Four stub lines that rhyme perfectly scored higher than real verse. Fix: a
   rhyme only counts if *both* lines have at least 5 syllables.
2. **One-line speeches** (found by watching the training log). In the first
   real run, rhyme went *down* while reward went up: the model learned to
   write a single clean line (1.5 lines per answer on average), collecting
   the meter/variety/ending bonuses with zero risk. Fix: fluency bonuses are
   multiplied by **coverage** = min(1, lines / 4).
3. **Rhyme-family collapse** (found by reading samples, then confirmed by a
   new eval metric). Run v1 reached a 92% strict rhyme rate, but nearly every
   line ended in the same sound: *be / see / he / thee / me*. Its general
   perplexity also more than doubled (25 -> 60) as it drifted away from normal
   English to chase rhymes. Its eval `quality` was the highest of any model,
   because quality measures form, not sense. Two consequences:
   - the deployment gate now also checks **perplexity** (doc 17), which
     blocks v1
   - a new eval metric, `sound_variety` (unique line-ending sounds / lines),
     makes collapse visible on the leaderboard
4. **Collapse, part two** (run v2). With "no credit for a repeated end word,
   one couplet per sound" and a doubled KL penalty, variety rose (0.25 ->
   0.48) and perplexity fell (60 -> 38). But the model still ended most lines
   in "-ee", because extra "-ee" lines were no longer *rewarded* but weren't
   *discouraged* either. Perplexity 38.0 also missed the deployment gate
   (1.5 x 25.3 = 37.95) by a hair. The gate was not loosened. Run v3 adds a
   penalty for every line beyond two ending on the same sound, and raises
   the KL penalty again (0.15).

| run | strict rhyme rate | sound variety | perplexity | deployable? |
|---|---|---|---|---|
| base | 0% | 0.99 | 25.3 | - |
| v1 | 92% | 0.25 | 60.0 | no (perplexity) |
| v2 | 52% | 0.48 | 38.0 | no (perplexity, by 0.07) |
| v3 | 2.3% | 0.96 | 30.0 | **yes**: also meter 75% -> 92%, endings 81% -> 98% |

Every one of these is a regression test in `tests/test_grpo.py`. v1 and v2
are kept as the `rhymer_v1` and `rhymer_v2` adapters: cautionary examples on
the leaderboard.

The general lessons: **the model optimises exactly what you measure, not what
you meant**, and a single headline number (92% rhyme!) can hide a broken
model. Always read samples, and add an eval for every failure you find.

## Results: three runs map a trade-off

The KL penalty is a dial between "chase the reward" and "stay close to the
original model". The three runs landed at three points on that curve:

- **v1** (KL 0.04): almost every line rhymes, but on one sound, and the
  language degraded (perplexity 60). Great score, bad model.
- **v2** (KL 0.08, variety rules): half the lines rhyme with more variety;
  perplexity 38 just fails the deployment gate.
- **v3** (KL 0.15, sound-repeat penalty): fluent (perplexity 30), clearly
  better verse form (meter 92%, endings 98%, quality 0.79 vs 0.68), but
  rhyme barely moved (2.3%). Within 250 steps on a CPU, the strong KL leash
  meant the policy spent its budget on the easier wins.

v3 is the adapter `checkpoints/adapters/rhymer`, merged into
`checkpoints/main_rhymer`, and deployed by the cluster as `v3-rhymer`.

**A good next experiment:** a run between v2 and v3 (`--beta-kl 0.1`), or
v3's settings with more steps, to look for a model that rhymes often *and*
passes the gate. On a machine with more cores, 1,000 steps take the same
time 250 take here.

## Try it

```bash
python -m forge.lab.grpo --steps 250        # ~25 min on 2 CPU cores, much faster on more
python -m forge.lab.evals --model checkpoints/main --adapter checkpoints/adapters/rhymer --name rhymer
```

## Go deeper

- Shao et al., *DeepSeekMath* (introduced GRPO): https://arxiv.org/abs/2402.03300
- DeepSeek-AI, *DeepSeek-R1*: https://arxiv.org/abs/2501.12948
- Schulman et al., *Proximal Policy Optimization*: https://arxiv.org/abs/1707.06347
- Lilian Weng, *Reward Hacking in Reinforcement Learning*: https://lilianweng.github.io/posts/2024-11-28-reward-hacking/

## Check yourself

1. If all 12 answers in a group get the same reward, what are their
   advantages, and what does the model learn from that group?
2. Why does turning the KL penalty to zero usually make reward hacking worse?
