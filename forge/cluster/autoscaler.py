"""Autoscaler: add replicas under load, remove them when quiet.

Every tick it looks at the stable version's replicas:

  load per replica = (requests in flight + requests queued) / ready replicas

  scale UP   when load > target_load, or p95 time-to-first-token breaks the
             SLO, continuously for `up_sustain_s`  (a short spike shouldn't
             trigger a slow, expensive start)
  scale DOWN when load < down_load continuously for `down_sustain_s`
             (much longer than up: removing capacity too eagerly causes
             flapping)
  COOLDOWN   after any action, wait `cooldown_s` before the next, because a
             new replica needs time to start and absorb load
  SELF-HEAL  if fewer than min_replicas are alive (e.g. one crashed), start
             a replacement immediately

Scaling down always drains the least-busy replica, so no request is dropped.

See docs/16-autoscaling.md.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .metrics import MetricsStore
from .pool import ReplicaPool


@dataclass
class ScalePolicy:
    min_replicas: int = 1
    max_replicas: int = 4
    target_load: float = 3.0  # in-flight + queued requests per replica
    down_load: float = 1.0
    ttft_slo_ms: float = 2500.0
    up_sustain_s: float = 3.0
    down_sustain_s: float = 15.0
    cooldown_s: float = 8.0


@dataclass
class Autoscaler:
    pool: ReplicaPool
    metrics: MetricsStore
    policy: ScalePolicy = field(default_factory=ScalePolicy)
    on_event: Callable[[dict], None] = lambda e: None
    enabled: bool = True
    last_action: float = 0.0
    _over_since: float | None = None
    _under_since: float | None = None
    last_signal: dict = field(default_factory=dict)
    decisions: list = field(default_factory=list)

    def signal(self, version: str) -> dict:
        ready = self.pool.ready(version)
        queued = sum(r.inflight + r.engine.get("waiting", 0) for r in ready)
        load = queued / max(1, len(ready))
        p95 = self.metrics.stats(seconds=10, version=version)["p95_ttft_ms"]
        return {"version": version, "ready": len(ready), "alive": len(self.pool.alive(version)),
                "load": round(load, 2), "p95_ttft_ms": p95}

    def tick(self, version: str, now: float | None = None) -> str | None:
        """One control step. Returns 'up', 'down', 'heal' or None."""
        now = now or time.time()
        s = self.signal(version)
        self.last_signal = s
        p = self.policy
        if s["alive"] < p.min_replicas:  # self-healing ignores cooldown and `enabled`
            self.pool.spawn(version, reason=f"self-heal: {s['alive']} alive < min {p.min_replicas}")
            return self._decide("heal", f"only {s['alive']} alive, min is {p.min_replicas}", s, now)
        if not self.enabled or s["ready"] == 0:
            return None
        hot = s["load"] > p.target_load or (s["p95_ttft_ms"] or 0) > p.ttft_slo_ms
        cold = s["load"] < p.down_load
        self._over_since = (self._over_since or now) if hot else None
        self._under_since = (self._under_since or now) if cold else None
        if now - self.last_action < p.cooldown_s:
            return None
        if hot and now - self._over_since >= p.up_sustain_s and s["alive"] < p.max_replicas:
            why = (f"load {s['load']} > {p.target_load}" if s["load"] > p.target_load
                   else f"p95 TTFT {s['p95_ttft_ms']} ms > SLO {p.ttft_slo_ms} ms")
            self.pool.spawn(version, reason=f"scale up: {why} for {p.up_sustain_s:.0f}s")
            self._over_since = None
            return self._decide("up", why, s, now)
        if cold and now - self._under_since >= p.down_sustain_s and s["ready"] > p.min_replicas:
            victim = min(self.pool.ready(version), key=lambda r: (r.inflight, -r.started_at))
            why = f"load {s['load']} < {p.down_load} for {p.down_sustain_s:.0f}s"
            self.pool.drain(victim, reason=f"scale down: {why}")
            self._under_since = None
            return self._decide("down", why, s, now)
        return None

    def _decide(self, action: str, why: str, s: dict, now: float) -> str:
        self.last_action = now
        d = {"t": now, "action": action, "why": why, "signal": s}
        self.decisions.append(d)
        self.decisions = self.decisions[-50:]
        self.on_event({"type": "scale", **d})
        return action

    def state(self) -> dict:
        return {"enabled": self.enabled, "policy": asdict(self.policy), "signal": self.last_signal,
                "decisions": self.decisions[-12:]}
