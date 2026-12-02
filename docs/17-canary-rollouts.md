# 17. Canary rollouts: deploy gradually, roll back automatically

**In one sentence:** give a new model version a small slice of real
traffic, compare it against the current version on errors, latency **and
answer quality**, and only widen the slice if it holds up; otherwise undo it
automatically.

**Code:** `forge/cluster/rollout.py`, `forge/cluster/registry.py` &nbsp;
**Tests:** `tests/test_cluster_logic.py`, `tests/test_cluster_integration.py`

## Why "canary"?

Miners carried canaries underground: if the air turned bad, the bird showed
it first. A canary deployment exposes a small share of users to a new
version first, so a problem hurts 10% of traffic for a short time instead of
everyone.

## The registry: what can be deployed

`cluster/registry.json` lists versions: which checkpoint, draft model,
adapters and (for demos) injected faults. The defaults:

| version | what it is | expected outcome |
|---|---|---|
| `v1` | the first, pre-dropout model | similar; passes or fails narrowly |
| `v2` | dropout model + adapters + speculation (stable) | - |
| `v3-rhymer` | GRPO rhyme-tuned, merged | should **pass** and be promoted |
| `v3-slow` | the rhymer, but every request +600 ms | **latency gate** rolls it back |
| `v3-broken` | weights corrupted with noise | **offline gate** blocks it; if forced, the **quality gate** rolls it back |

## The gates, in order

1. **Offline gate** (before any traffic), using the Lab leaderboard (doc 11):
   - **quality** must be at least stable's minus 0.10. `v3-broken` (0.33 vs
     0.68) is refused here.
   - **perplexity** must be at most 1.5x stable's. Quality measures *form*
     (rhyme, meter, stopping); perplexity catches a model that drifted away
     from sensible language while its form metrics look great. The first
     RL-tuned model (doc 14) scored the *highest* quality ever, with
     perplexity 60 vs 25, and this gate is what stops it.
   You can force a refused version past the offline gate to watch the live
   gates work.
2. **Stages:** 10% -> 50% -> 100% of traffic. Each stage lasts at least 20 s
   **and** 10 canary requests (too few requests and the numbers are noise).
3. At the end of each stage, compare canary vs stable **over the same time
   window**:

| gate | passes if |
|---|---|
| errors | canary error rate <= max(5%, stable + 2%) |
| latency | canary p95 TTFT <= 1.5 x stable + 150 ms |
| quality | canary **online** quality >= stable - 0.05, measured since the rollout began (so evidence accumulates), on base-model answers only |
| traffic | the canary actually served >= 3 requests |

4. **Fast fail:** at any moment, >= 30% errors over >= 8 canary requests
   means immediate rollback, without waiting for the stage to end.
5. **Promotion** after the 100% stage: the new version becomes stable, is
   scaled to the old version's replica count, and the old replicas are
   drained.
6. **Rollback** at any failure: weights back to 100% stable, canary replicas
   drained, the reason recorded in history.

## "Online quality": the Lab inside the cluster

The gateway keeps the text of recent answers. The quality gate scores the
canary's live answers with **the same verse analysis and weights as the
offline eval suite** (`forge/cluster/metrics.py::online_quality`), minus one
term: stop rate. Live requests carry each client's own `max_tokens`, so "it
didn't stop" mostly measures the client's budget, not the model. This catches the nastiest kind of bad deployment: one
that is fast, never errors, and is simply *worse*.

## The live demos

![canary at 50%](img/cluster_canary.png)
*`v3-rhymer` mid-rollout: 10% stage passed, 50% active, all gates green. It was promoted to stable 40 seconds later.*

![slow canary rolled back](img/cluster_slow_rollback.png)
*`v3-slow` rolled back at 10%: p95 time-to-first-token 633 ms vs a 203 ms limit.*

![broken canary rolled back](img/cluster_rollback.png)
*`v3-broken` forced past the offline gate. At 10% traffic its errors (0) and
latency (42 ms vs stable's 55 ms) were fine, but its live quality was
**0.389 vs a limit of 0.589**: rolled back automatically at the first stage,
with every client request still answered. Earlier in the same run, spike
traffic had grown the cluster to 3 replicas.*

The integration tests also prove that an always-failing canary is rolled
back while **all 30 client requests succeed** (failover rescues them), and
that a healthy canary walks all stages and gets promoted.

## Try it

```bash
make cluster
# console: Traffic "steady", then Deploy -> v3-rhymer -> Canary, and watch the stages
curl -X POST localhost:9000/cluster/rollout -H 'Content-Type: application/json' -d '{"version":"v3-slow"}'
curl -X POST localhost:9000/cluster/fault -H 'Content-Type: application/json' \
  -d '{"version":"v3-rhymer","error_rate":0.5}'     # inject errors into a running canary
```

## Go deeper

- Google SRE workbook, *Canarying Releases*: https://sre.google/workbook/canarying-releases/
- Kayenta, Netflix and Google's open-source automated canary analysis: https://github.com/spinnaker/kayenta

## Check yourself

1. Why compare canary and stable over the **same** time window, instead of
   comparing the canary against yesterday's numbers?
2. `v3-slow` passes the offline gate. Which live gate catches it, and roughly
   how long into the rollout?

## Two lessons from building it

- **Compare like with like.** In the first full demo, a genuinely better
  canary failed the quality gate at 100%. LoRA-adapter requests can only run
  on versions that have the adapters (stable), and the rhyme-trained adapters'
  answers inflated *stable's* online quality. The gate now scores base-model
  answers only (`test_quality_comparison_ignores_adapter_traffic`).
- **Don't score what the client controls.** Next, a good canary failed
  because it writes fuller speeches and so hit the clients' random token
  budgets more often, which looked like "failing to stop". Online quality
  now leaves stop rate out.
- **Small samples are noisy.** About 10 answers per stage give a jumpy
  quality score, so quality accumulates over the whole rollout while errors
  and latency stay per-stage (they should reflect current behaviour).
