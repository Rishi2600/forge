"""Cluster control logic, tested without processes: routing, autoscaling, canary gates.

Fake pools and hand-made request records let every decision be checked
deterministically and instantly.
"""

import time

from forge.cluster.autoscaler import Autoscaler, ScalePolicy
from forge.cluster.metrics import MetricsStore, RequestRecord
from forge.cluster.pool import Replica
from forge.cluster.router import Router, pick_version


# ------------------------------------------------------------------ fakes
class FakePool:
    def __init__(self):
        self.replicas = {}
        self.n = 0
        self.log = []

    def spawn(self, version, reason=""):
        self.n += 1
        r = Replica(f"r{self.n}", version, 8000 + self.n, None, state="ready")
        self.replicas[r.id] = r
        self.log.append(("spawn", version, reason))
        return r

    def drain(self, rep, reason=""):
        rep.state = "draining"
        self.log.append(("drain", rep.version, reason))

    def ready(self, version=None):
        return [r for r in self.replicas.values() if r.state == "ready" and (version is None or r.version == version)]

    def alive(self, version=None):
        return [r for r in self.replicas.values() if r.state in ("starting", "ready")
                and (version is None or r.version == version)]


# ----------------------------------------------------------------- router
def reps(n):
    return [Replica(f"r{i}", "v1", 9000 + i, None, state="ready") for i in range(n)]


def test_prefix_routing_is_sticky_and_stable_under_scale_out():
    router = Router("prefix", seed=0)
    four = reps(4)
    keys = [f"prompt number {i}" for i in range(400)]
    before = {k: router.choose(four, k).id for k in keys}
    assert all(router.choose(four, k).id == before[k] for k in keys)  # sticky
    five = four + [Replica("r_new", "v1", 9999, None, state="ready")]
    after = {k: router.choose(five, k).id for k in keys}
    moved = sum(before[k] != after[k] for k in keys)
    assert all(after[k] == "r_new" for k in keys if before[k] != after[k]), "keys only move to the new replica"
    assert 0.1 < moved / len(keys) < 0.35  # about 1/5 of keys move, not all of them


def test_prefix_routing_avoids_overloaded_replica():
    router = Router("prefix", seed=0)
    rs = reps(3)
    fav = router.choose(rs, "hot prefix")
    fav.inflight = 20
    assert router.choose(rs, "hot prefix").id != fav.id


def test_round_robin_and_least_loaded():
    rs = reps(3)
    rr = Router("round_robin")
    assert [rr.choose(rs, "k").id for _ in range(6)] == ["r0", "r1", "r2", "r0", "r1", "r2"]
    rs[0].inflight, rs[1].inflight, rs[2].inflight = 5, 1, 3
    assert Router("least_loaded").choose(rs, "k").id == "r1"


def test_pick_version_weights():
    import random

    rng = random.Random(0)
    picks = [pick_version({"a": 0.9, "b": 0.1}, rng) for _ in range(5000)]
    assert 0.07 < picks.count("b") / 5000 < 0.13


# ------------------------------------------------------------- autoscaler
def test_autoscaler_scales_up_after_sustained_load_with_cooldown():
    pool, m = FakePool(), MetricsStore()
    pool.spawn("v1")
    a = Autoscaler(pool, m, ScalePolicy(min_replicas=1, max_replicas=3, target_load=4, up_sustain_s=3,
                                        cooldown_s=8, down_sustain_s=15))
    pool.ready()[0].inflight = 10
    t = 1000.0
    assert a.tick("v1", t) is None  # hot, but not for long enough yet
    assert a.tick("v1", t + 3.1) == "up"
    assert len(pool.alive("v1")) == 2
    for r in pool.ready():
        r.inflight = 10
    assert a.tick("v1", t + 5) is None  # still in cooldown (but load stays high from here on)
    assert a.tick("v1", t + 12) == "up"  # cooldown over and load sustained since t+5
    assert len(pool.alive("v1")) == 3
    for r in pool.ready():
        r.inflight = 10
    a.tick("v1", t + 30)
    assert a.tick("v1", t + 34) is None, "never above max_replicas"


def test_autoscaler_scales_down_slowly_and_self_heals():
    pool, m = FakePool(), MetricsStore()
    for _ in range(3):
        pool.spawn("v1")
    a = Autoscaler(pool, m, ScalePolicy(min_replicas=1, max_replicas=4, down_load=1, down_sustain_s=15, cooldown_s=8))
    t = 2000.0
    assert a.tick("v1", t) is None
    assert a.tick("v1", t + 10) is None
    assert a.tick("v1", t + 15.5) == "down"
    assert len(pool.ready("v1")) == 2
    for r in list(pool.replicas.values()):  # everything crashes
        r.state = "dead"
    assert a.tick("v1", t + 16) == "heal"
    assert len(pool.alive("v1")) == 1
