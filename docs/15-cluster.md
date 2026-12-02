# 15. Forge Cluster: gateway, replicas, routing and failover

**In one sentence:** run several copies (replicas) of the engine behind one
front door (the gateway), which picks a replica for every request and rescues
requests when a replica dies.

**Code:** `forge/cluster/` (`gateway.py`, `pool.py`, `router.py`, `metrics.py`)
&nbsp; **Tests:** `tests/test_cluster_logic.py`, `tests/test_cluster_integration.py`

## Why more than one engine?

One engine on one machine has a ceiling. Real services run many replicas so
they can (a) serve more users, (b) survive crashes, and (c) roll out new
model versions gradually (doc 17). Each Forge replica is a normal
`python -m forge.server` process with its own model copy and KV cache.

```
            clients (OpenAI SDK, curl, load generator)
                          |
                 +--------v---------+
                 |     gateway      |  :9000   picks version -> replica,
                 |  (forge.cluster) |          measures, fails over
                 +---+------+---+---+
                     |      |   |
              +------+   +--+   +------+
              v          v             v
          replica r1  replica r2   replica r3     each: forge.server on its own port
           (v2)        (v2)         (v3 canary)    with its own engine + KV cache
```

## Replica lifecycle (`pool.py`)

`starting -> ready -> draining -> stopped`, or `dead` if it crashes.

- **Health checks** every 0.5 s (`GET /api/state`) also collect each
  replica's queue, KV usage and throughput.
- **Draining** is how replicas leave politely: no new requests, finish the
  in-flight ones, then exit. Scaling down and rollbacks always drain.

## Routing (`router.py`)

| policy | how | good for |
|---|---|---|
| `round_robin` | take turns | simple, fair |
| `least_loaded` | fewest requests in flight + queued | uneven request sizes |
| `prefix` (default) | same prompt beginning -> same replica | **prefix-cache hits** |

Prefix routing uses **rendezvous hashing**: each replica gets the score
`hash(prefix, replica_id)` and the highest wins. When a replica is added,
only about 1/N of prefixes move to it and the rest keep their replica and its
warm cache (`test_prefix_routing_is_sticky_and_stable_under_scale_out`). If
the favourite replica is overloaded, the request goes to the least-loaded
one instead.

## Failover, even mid-answer

The gateway always streams from replicas. If a replica fails (error status,
crash, dropped connection), the gateway asks another replica to **continue**:
it sends `prompt + text generated so far` with the remaining token budget.
The client sees one uninterrupted answer. The integration test kills the
serving replica 0.8 s into a ~3 s answer, and the answer completes with
`failovers: 1`.

Failed attempts are still **recorded against the replica and version that
failed**, so a crashing canary can't hide behind failover (doc 17).

## Try it

```bash
make cluster          # gateway + console on http://127.0.0.1:9000
# in the console: Traffic "spike", then "Kill replica", and watch the red failover particles
curl localhost:9000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"ROMEO:\n","max_tokens":40}'      # response includes forge.replica and forge.version
```

## Go deeper

- Rendezvous hashing (overview and history): https://en.wikipedia.org/wiki/Rendezvous_hashing
- SGLang router (cache-aware routing): https://docs.sglang.ai/
- Google SRE book, *Load Balancing in the Datacenter*: https://sre.google/sre-book/load-balancing-datacenter/

## Check yourself

1. With plain `hash(prefix) % N` instead of rendezvous hashing, what happens
   to cache hit rates when N goes from 4 to 5?
2. Why should a failed canary attempt count against the canary even if the
   client's request eventually succeeded on another replica?
