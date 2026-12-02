"""Cluster control logic, tested without processes: routing, autoscaling, canary gates,
replica ports and health checks.

Fake pools and hand-made request records let every decision be checked
deterministically and instantly.
"""

import asyncio
import socket
import subprocess
import time

import httpx

from forge.cluster.autoscaler import Autoscaler, ScalePolicy
from forge.cluster.metrics import MetricsStore, RequestRecord
from forge.cluster.pool import Replica, ReplicaPool
from forge.cluster.rollout import GateRules, RolloutController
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


class FakeRegistry:
    def __init__(self, offline=None, ppl=None):
        self.stable = "v1"
        self.versions = {"v1": {}, "v2": {}, "bad": {}}
        self.offline = offline or {}
        self.ppl = ppl or {}

    def set_stable(self, v):
        self.stable = v

    def available(self, v):
        return True

    def offline_quality(self, v):
        return self.offline.get(v)

    def offline_ppl(self, v):
        return self.ppl.get(v)


GOOD = "The morning sun doth rise upon the hill,\nAnd all the valley lies in silence still.\n"
BAD = "zq xv zq xv zq xv zq xv zq xv\n"


def add(metrics, version, n, ttft=0.1, ok=True, text=GOOD, t=None):
    now = t or time.time()
    for _ in range(n):
        metrics.add(RequestRecord(t_start=now, version=version, replica="x", t_first=now + ttft, t_end=now + ttft + 0.2,
                                  ok=ok, status="ok" if ok else "error", finish_reason="stop", tokens=20, text=text))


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


# ----------------------------------------------------------------- rollout
def controller(offline=None, ppl=None, **rules):
    pool, m = FakePool(), MetricsStore()
    reg = FakeRegistry(offline, ppl)
    pool.spawn("v1")
    r = GateRules(stage_s=10, min_requests=5, **rules)
    return RolloutController(reg, pool, m, r), pool, m, reg


def run_stage(c, m, version_quality, t, canary_ttft=0.1, canary_ok=True, canary_text=GOOD):
    add(m, "v1", 20, ttft=0.1, t=t)
    add(m, c.canary, 10, ttft=canary_ttft, ok=canary_ok, text=canary_text, t=t)
    c.tick(t + 11)


def test_offline_gate_blocks_bad_version_unless_forced():
    c, pool, m, reg = controller(offline={"v1": 0.70, "bad": 0.40})
    res = c.start("bad")
    assert not res["ok"] and "offline" in res["reason"]
    assert c.state == "idle" and not pool.alive("bad")
    assert c.start("bad", force=True)["ok"]


def test_healthy_canary_walks_all_stages_and_is_promoted():
    c, pool, m, reg = controller()
    assert c.start("v2")["ok"]
    t = time.time()
    c.tick(t)  # canary replica is ready -> stage 0
    assert c.weights == {"v1": 0.9, "v2": 0.1}
    for stage_weight in (0.5, 1.0):
        c.stage_started = t
        run_stage(c, m, None, t)
        t += 0.001
        assert c.state in ("canary", "promoting")
    c.stage_started = t
    run_stage(c, m, None, t)
    assert c.state == "promoting" and reg.stable == "v2"
    c.tick(time.time())
    assert c.state == "idle"
    assert any(e[0] == "drain" and e[1] == "v1" for e in pool.log), "old version drained after promotion"


def test_slow_canary_is_rolled_back():
    c, pool, m, reg = controller()
    c.start("v2")
    t = time.time()
    c.tick(t)
    c.stage_started = t
    run_stage(c, m, None, t, canary_ttft=1.5)
    assert c.state == "idle" and reg.stable == "v1"
    assert c.weights == {"v1": 1.0}
    assert c.history[-1]["outcome"] == "rolled_back" and "latency" in c.history[-1]["reason"]


def test_gibberish_canary_fails_quality_gate():
    c, pool, m, reg = controller()
    c.start("bad", force=True)
    t = time.time()
    c.tick(t)
    c.stage_started = t
    run_stage(c, m, None, t, canary_text=BAD)
    assert c.history[-1]["outcome"] == "rolled_back" and "quality" in c.history[-1]["reason"]


def test_erroring_canary_fast_fails_mid_stage():
    c, pool, m, reg = controller()
    c.start("v2")
    t = time.time()
    c.tick(t)
    c.stage_started = t
    add(m, "v2", 10, ok=False, t=t)
    c.tick(t + 1)  # long before the stage would end
    assert c.history[-1]["outcome"] == "rolled_back" and "fast fail" in c.history[-1]["reason"]


def test_offline_perplexity_gate_blocks_drifted_model():
    """Good-looking form metrics, but the model drifted (like GRPO v1: ppl 25 -> 60)."""
    c, pool, m, reg = controller(offline={"v1": 0.70, "v2": 0.95}, ppl={"v1": 25.0, "v2": 60.0})
    res = c.start("v2")
    assert not res["ok"] and "perplexity" in res["reason"]
    c2, *_ = controller(offline={"v1": 0.70, "v2": 0.95}, ppl={"v1": 25.0, "v2": 30.0})
    assert c2.start("v2")["ok"]


def test_quality_comparison_ignores_adapter_traffic():
    """Found in the live demo: stable's adapter answers inflated its quality and failed a good canary."""
    m = MetricsStore()
    add(m, "v1", 10, text=BAD)  # stable's base-model answers: poor
    now = time.time()
    for _ in range(10):  # stable's adapter answers: excellent, but not comparable
        m.add(RequestRecord(t_start=now, version="v1", replica="x", t_first=now + 0.1, t_end=now + 0.3, ok=True,
                            status="ok", finish_reason="stop", tokens=20, text=GOOD, adapter="forge-shakespeare:rhymer"))
    assert m.stats(seconds=60, version="v1", with_quality=True)["quality"] < 0.6


# -------------------------------------------------------------------- pool
class SpecRegistry:
    def get(self, version):
        return {"checkpoint": "checkpoints/none"}


class NoProcess:
    """Stands in for subprocess.Popen: the pool's bookkeeping runs, no process starts."""

    def __init__(self, *args, stdout=None, **kwargs):
        if stdout is not None:
            stdout.close()

    def poll(self):
        return None


def test_spawn_never_hands_out_the_same_port_twice(tmp_path, monkeypatch):
    """Found by a flaky integration test: with the base port busy, two replicas
    spawned back to back were both given the next port, and the second one
    crashed with "address already in use"."""
    monkeypatch.setattr(subprocess, "Popen", NoProcess)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        base = busy.getsockname()[1]
        pool = ReplicaPool(SpecRegistry(), base_port=base, log_dir=tmp_path)
        a, b = pool.spawn("v1"), pool.spawn("v1")
    assert base not in (a.port, b.port)
    assert a.port != b.port


def test_health_check_rejects_another_replica_answering_on_the_port(tmp_path):
    """If a replica fails to bind its port, another replica may be answering there.
    That must not make it look healthy."""
    answering = {"id": "r1"}

    def handler(request):
        return httpx.Response(200, json={"replica": {"id": answering["id"], "version": "v1"},
                                         "live": {"waiting": 0}, "engine": {"num_blocks": 64}})

    pool = ReplicaPool(SpecRegistry(), log_dir=tmp_path)
    pool._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    rep = Replica("r2", "v1", 9999, NoProcess())

    async def check_twice():
        await pool._check(rep)  # r1 answers on r2's port
        first = (rep.state, rep.health_failures)
        answering["id"] = "r2"
        await pool._check(rep)  # now r2 itself answers
        return first

    assert asyncio.run(check_twice()) == ("starting", 1)
    assert rep.state == "ready"
