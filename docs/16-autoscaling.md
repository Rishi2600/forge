# 16. Autoscaling: the right number of replicas, automatically

**In one sentence:** add replicas when they're overloaded, remove them when
they're idle, and replace them when they crash, using rules that don't
overreact.

**Code:** `forge/cluster/autoscaler.py` &nbsp; **Tests:** `tests/test_cluster_logic.py`

## The signal

```
load per replica = (requests in flight + requests queued) / ready replicas
```

plus p95 time-to-first-token (TTFT) as a user-facing safety net.

## The rules

| rule | default | why |
|---|---|---|
| scale **up** when load > target | 3.0 (`--target-load`) | replicas are saturated |
| ... or p95 TTFT > SLO | 2500 ms | users are waiting, whatever the cause |
| ... for at least | 3 s | ignore blips |
| scale **down** when load < | 1.0 | mostly idle |
| ... for at least | 15 s | removing capacity too eagerly causes flapping |
| **cooldown** after any action | 8 s | a new replica needs time to start and absorb load |
| **self-heal** below `min_replicas` | immediately | a crash shouldn't wait for traffic to notice |
| bounds | min 1, max 4 | cost and capacity limits |

Scale-down always **drains** the least-busy replica, so nobody's answer is
cut off.

Why slow down, fast up? Being under capacity hurts users right now. Being
over capacity just costs a little money for a few seconds. Asymmetric timers
are standard practice: Kubernetes' Horizontal Pod Autoscaler waits 5 minutes
before scaling down by default.

## What it looks like

In the console (`docs/img/cluster_spike.png`), a spike to 30 requests/s made
the autoscaler log "scale up: load 53.0 > 3.0" and, after its cooldown,
"load 56.0 > 3.0", growing to 3 replicas. Once load stays below 1.0 per replica for 15 seconds, it
drains them again, one at a time, each after its own cooldown.

**On a 2-core machine,** extra replicas compete for the same CPU, so they
don't add real throughput; the decisions and mechanics are what you see.
On a machine with 8+ cores (`--threads-per-replica 2 --max 6`), each replica
gets its own cores and the throughput gain becomes real.

## Try it

```bash
make cluster
python -m forge.cluster.loadgen --pattern spike --seconds 90   # or the console's traffic buttons
```

## Go deeper

- Kubernetes Horizontal Pod Autoscaler: https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- Google SRE book, *Handling Overload*: https://sre.google/sre-book/handling-overload/

## Check yourself

1. What would happen with `up_sustain = 0` and `cooldown = 0` during spiky
   traffic?
2. Why measure load as requests per replica rather than CPU usage, for an LLM
   server?
