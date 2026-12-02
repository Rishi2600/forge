"""Routing: which replica should serve this request?

Three policies:
  round_robin    take turns. Simple and fair, but ignores load and caches.
  least_loaded   fewest requests in flight. Good for uneven request sizes.
  prefix         send requests that start with the same text to the same
                 replica, so its prefix cache (doc 05) gets reused. Uses
                 rendezvous hashing: every replica gets a score
                 hash(prefix, replica_id) and the highest wins. When a replica
                 is added or removed, only the prefixes that belonged to it
                 move; everyone else keeps their replica (and their cache).
                 If the favourite is overloaded, fall back to least_loaded.

Production routers such as SGLang's router and llm-d use the same idea.

See docs/15-cluster.md.
"""

from __future__ import annotations

import hashlib
import itertools
import random

from .pool import Replica

POLICIES = ("prefix", "least_loaded", "round_robin")


def _score(key: str, rid: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{key}|{rid}".encode(), digest_size=8).digest(), "big")


def prefix_key(prompt: str, chars: int = 160) -> str:
    return prompt[:chars]


class Router:
    def __init__(self, policy: str = "prefix", seed: int | None = None):
        assert policy in POLICIES
        self.policy = policy
        self._rr = itertools.count()
        self.rng = random.Random(seed)
        self.affinity_hits = 0
        self.affinity_misses = 0

    def load(self, r: Replica) -> float:
        return r.inflight + r.engine.get("waiting", 0)

    def choose(self, replicas: list[Replica], key: str, exclude: set[str] = frozenset()) -> Replica | None:
        cands = [r for r in replicas if r.id not in exclude]
        if not cands:
            return None
        if self.policy == "round_robin":
            return cands[next(self._rr) % len(cands)]
        least = min(cands, key=lambda r: (self.load(r), self.rng.random()))
        if self.policy == "least_loaded":
            return least
        best = max(cands, key=lambda r: _score(key, r.id))
        avg = sum(self.load(r) for r in cands) / len(cands)
        if self.load(best) > max(3.0, 1.5 * avg + 2):  # don't pile onto a hot replica
            self.affinity_misses += 1
            return least
        self.affinity_hits += 1
        return best


def pick_version(weights: dict[str, float], rng: random.Random) -> str:
    """Weighted random choice, e.g. {'v2': 0.9, 'v3': 0.1} during a canary."""
    total = sum(weights.values())
    x = rng.random() * total
    for v, w in weights.items():
        x -= w
        if x <= 0:
            return v
    return next(iter(weights))
