"""Canary rollouts with eval-gated promotion and automatic rollback.

Deploying a new model version to everyone at once is risky: it might be
slower, crash, or simply write worse text. A canary rollout exposes it
gradually and lets measurements decide:

  0. OFFLINE GATE  before any live traffic: the version's Lab eval quality
                   (lab/leaderboard.json) must not be much worse than stable's,
                   and its perplexity must not be much higher (quality measures
                   form; perplexity catches a model that drifted away from
                   sensible language)
  1. start one canary replica of the new version
  2. stages: 10% of traffic -> 50% -> 100%. Each stage lasts at least
     `stage_s` seconds and `min_requests` canary requests, then the gates are
     checked, comparing canary against stable over the same window:
        errors   canary error rate <= max(max_error_rate, stable + error_margin)
        latency  canary p95 TTFT <= stable p95 * ttft_ratio + ttft_slack_ms
        quality  canary online quality >= stable online quality - quality_drop
                 (measured since the rollout began, so evidence accumulates)
     All pass -> next stage. Any fails -> ROLLBACK.
  3. FAST FAIL: at any moment, if the canary's error rate is far above the
     limit, roll back immediately without waiting for the stage to end
  4. PROMOTE after the 100% stage: the new version becomes stable, extra
     replicas of it are started, and the old version's replicas are drained.

Rollback = traffic weights back to 100% stable, then drain the canary
replicas. No request is dropped: draining waits for in-flight requests.

See docs/17-canary-rollouts.md.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .metrics import MetricsStore
from .pool import ReplicaPool
from .registry import Registry
from .router import pick_version


@dataclass
class GateRules:
    stages: tuple = (0.1, 0.5, 1.0)
    stage_s: float = 20.0
    min_requests: int = 10
    max_stage_s: float = 90.0  # give up waiting for traffic after this long and judge what we have
    max_error_rate: float = 0.05
    error_margin: float = 0.02
    ttft_ratio: float = 1.5
    ttft_slack_ms: float = 150.0
    quality_drop: float = 0.05
    offline_drop: float = 0.10
    offline_ppl_ratio: float = 1.5  # perplexity may be at most 1.5x stable's (catches drift form metrics miss)
    fast_fail_error_rate: float = 0.30
    fast_fail_min_requests: int = 8


@dataclass
class RolloutController:
    registry: Registry
    pool: ReplicaPool
    metrics: MetricsStore
    rules: GateRules = field(default_factory=GateRules)
    on_event: Callable[[dict], None] = lambda e: None
    rng: random.Random = field(default_factory=random.Random)
    state: str = "idle"  # idle | starting | canary | promoting
    canary: str | None = None
    stage: int = -1
    stage_started: float = 0.0
    weights: dict = field(default_factory=dict)
    last_checks: list = field(default_factory=list)
    history: list = field(default_factory=list)
    started_at: float = 0.0

    def __post_init__(self):
        self.weights = {self.registry.stable: 1.0}

    @property
    def stable(self) -> str:
        return self.registry.stable

    def pick_version(self) -> str:
        return pick_version(self.weights, self.rng)

    # ------------------------------------------------------------- control
    def start(self, version: str, force: bool = False) -> dict:
        if self.state != "idle":
            return {"ok": False, "reason": f"a rollout is already {self.state}"}
        if version == self.stable:
            return {"ok": False, "reason": f"{version} is already stable"}
        if not self.registry.available(version):
            return {"ok": False, "reason": f"checkpoint for {version} not found (train or create it first)"}
        off_c, off_s = self.registry.offline_quality(version), self.registry.offline_quality(self.stable)
        offline = {"name": "offline eval", "canary": off_c, "stable": off_s,
                   "limit": None if off_s is None else round(off_s - self.rules.offline_drop, 4)}
        offline["pass"] = off_c is None or off_s is None or off_c >= off_s - self.rules.offline_drop
        ppl_c, ppl_s = self.registry.offline_ppl(version), self.registry.offline_ppl(self.stable)
        ppl = {"name": "offline perplexity", "canary": ppl_c, "stable": ppl_s,
               "limit": None if ppl_s is None else round(ppl_s * self.rules.offline_ppl_ratio, 2)}
        ppl["pass"] = ppl_c is None or ppl_s is None or ppl_c <= ppl_s * self.rules.offline_ppl_ratio
        checks = [offline, ppl]
        if not (offline["pass"] and ppl["pass"]) and not force:
            failed = [c for c in checks if not c["pass"]]
            reason = "; ".join(f"{c['name']} {c['canary']} vs limit {c['limit']}" for c in failed)
            self._record("blocked", version, checks, f"offline gate: {reason}")
            return {"ok": False, "reason": f"offline gate: {reason}", "checks": checks}
        self.canary = version
        self.state = "starting"
        self.started_at = time.time()
        self.last_checks = checks
        self.pool.spawn(version, reason=f"canary for rollout of {version}")
        self.on_event({"type": "rollout", "event": "start", "version": version, "stable": self.stable,
                       "checks": self.last_checks, "forced": force and not all(c["pass"] for c in checks)})
        return {"ok": True, "checks": checks}

    def tick(self, now: float | None = None) -> None:
        now = now or time.time()
        if self.state == "starting":
            if self.pool.ready(self.canary):
                self._enter_stage(0, now)
            elif not self.pool.alive(self.canary):
                self.rollback("canary replica failed to start")
            elif now - self.started_at > 120:
                self.rollback("canary replica took too long to start")
        elif self.state == "canary":
            if not self.pool.alive(self.canary):
                return self.rollback("canary replica died")
            stage_recs = self.metrics.stats(since=self.stage_started, seconds=None, version=self.canary)
            r = self.rules
            if (stage_recs["requests"] >= r.fast_fail_min_requests
                    and stage_recs["error_rate"] >= r.fast_fail_error_rate):
                return self.rollback(f"fast fail: canary error rate {stage_recs['error_rate']:.0%}")
            elapsed = now - self.stage_started
            enough = stage_recs["requests"] >= r.min_requests
            if (elapsed >= r.stage_s and enough) or elapsed >= r.max_stage_s:
                checks = self.evaluate()
                self.last_checks = checks
                if all(c["pass"] for c in checks):
                    self.on_event({"type": "rollout", "event": "stage_passed", "stage": self.stage,
                                   "weight": r.stages[self.stage], "checks": checks})
                    if self.stage + 1 < len(r.stages):
                        self._enter_stage(self.stage + 1, now)
                    else:
                        self.promote()
                else:
                    failed = ", ".join(c["name"] for c in checks if not c["pass"])
                    self.rollback(f"gate failed at {r.stages[self.stage]:.0%}: {failed}", checks)
        elif self.state == "promoting":
            new, old = self.stable, self._old_stable
            if len(self.pool.ready(new)) >= self._target or now - self._promote_t > 60:
                for rep in self.pool.alive(old):
                    self.pool.drain(rep, reason=f"replaced by {new}")
                self._record("promoted", new, self.last_checks, f"{new} is now stable (was {old})")
                self.on_event({"type": "rollout", "event": "done", "stable": new, "previous": old})
                self.state, self.canary = "idle", None

    def evaluate(self) -> list[dict]:
        r = self.rules
        c = self.metrics.stats(since=self.stage_started, seconds=None, version=self.canary, with_quality=True)
        s = self.metrics.stats(since=self.stage_started, seconds=None, version=self.stable, with_quality=True)
        if s["requests"] < 3:  # at 100% stable gets little traffic: compare against its recent history
            s = self.metrics.stats(seconds=120, version=self.stable, with_quality=True)
        err_limit = max(r.max_error_rate, s["error_rate"] + r.error_margin)
        checks = [{"name": "errors", "canary": c["error_rate"], "stable": s["error_rate"],
                   "limit": round(err_limit, 4), "pass": c["error_rate"] <= err_limit}]
        if c["p95_ttft_ms"] is not None and s["p95_ttft_ms"] is not None:
            lim = s["p95_ttft_ms"] * r.ttft_ratio + r.ttft_slack_ms
            checks.append({"name": "latency p95 TTFT", "canary": c["p95_ttft_ms"], "stable": s["p95_ttft_ms"],
                           "limit": round(lim, 1), "pass": c["p95_ttft_ms"] <= lim})
        # quality is noisy on a handful of answers, so it accumulates evidence
        # over the whole rollout (both versions, same period) instead of one stage
        cq = self.metrics.stats(since=self.started_at, seconds=None, version=self.canary, with_quality=True)
        sq = self.metrics.stats(since=self.started_at, seconds=None, version=self.stable, with_quality=True)
        if cq.get("quality") is not None and sq.get("quality") is not None:
            lim = sq["quality"] - r.quality_drop
            checks.append({"name": "quality", "canary": cq["quality"], "stable": sq["quality"],
                           "limit": round(lim, 4), "pass": cq["quality"] >= lim})
        checks.append({"name": "traffic", "canary": c["requests"], "stable": s["requests"],
                       "limit": 3, "pass": c["requests"] >= 3})
        return checks

    def rollback(self, reason: str, checks: list | None = None) -> None:
        version = self.canary
        self.weights = {self.stable: 1.0}
        for rep in self.pool.alive(version):
            self.pool.drain(rep, reason=f"rollback of {version}")
        self._record("rolled_back", version, checks or self.last_checks, reason)
        self.on_event({"type": "rollout", "event": "rollback", "version": version, "reason": reason,
                       "checks": checks or self.last_checks})
        self.state, self.canary, self.stage = "idle", None, -1

    def promote(self) -> None:
        old, new = self.stable, self.canary
        self._old_stable = old
        self._target = max(1, len(self.pool.alive(old)))
        for _ in range(self._target - len(self.pool.alive(new))):
            self.pool.spawn(new, reason=f"promotion: matching {old}'s replica count")
        self.registry.set_stable(new)
        self.weights = {new: 1.0}
        self._promote_t = time.time()
        self.state = "promoting"
        self.on_event({"type": "rollout", "event": "promote", "version": new, "previous": old})

    def _enter_stage(self, i: int, now: float) -> None:
        w = self.rules.stages[i]
        self.stage, self.stage_started, self.state = i, now, "canary"
        self.weights = {self.stable: round(1 - w, 3), self.canary: w} if w < 1 else {self.canary: 1.0}
        self.on_event({"type": "rollout", "event": "stage", "stage": i, "weight": w, "weights": self.weights})

    def _record(self, outcome: str, version: str | None, checks: list, reason: str) -> None:
        self.history.append({"t": time.time(), "version": version, "outcome": outcome, "reason": reason,
                             "checks": checks})
        self.history = self.history[-20:]

    def status(self) -> dict:
        r = self.rules
        return {"state": self.state, "stable": self.stable, "canary": self.canary, "stage": self.stage,
                "stages": list(r.stages), "weights": self.weights,
                "stage_elapsed": round(time.time() - self.stage_started, 1) if self.state == "canary" else None,
                "checks": self.last_checks, "history": self.history[-8:], "rules": asdict(r)}
