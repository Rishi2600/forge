"""Forge Cluster gateway: one OpenAI-compatible endpoint in front of many replicas.

For every request:
  1. pick a VERSION   (100% stable, or canary weights during a rollout)
  2. pick a REPLICA   of that version (router: prefix affinity / least loaded)
  3. stream the answer from the replica, measuring time-to-first-token
  4. if the replica fails (error status, crash, connection drop), FAIL OVER:
     ask another replica to continue from `prompt + text so far`, with the
     remaining token budget. The client sees one uninterrupted answer.
  5. record the outcome; failed attempts are recorded against the replica
     and version that failed, so canary error rates stay honest even when
     the client was rescued by failover.

A control loop runs the autoscaler and the rollout controller twice a second
and streams cluster state to the console over /cluster/events.

See docs/15-cluster.md.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

import httpx

from .autoscaler import Autoscaler, ScalePolicy
from .loadgen import LoadGenerator
from .metrics import MetricsStore, RequestRecord
from .pool import ReplicaPool
from .registry import Registry
from .rollout import GateRules, RolloutController
from .router import Router, prefix_key


@dataclass
class ClusterConfig:
    port: int = 9000
    registry: str = "cluster/registry.json"
    base_port: int = 8100
    threads_per_replica: int = 1
    num_blocks: int = 160
    routing: str = "prefix"
    autoscale: bool = True
    policy: ScalePolicy = field(default_factory=ScalePolicy)
    rules: GateRules = field(default_factory=GateRules)
    log_dir: str = "logs/replicas"
    model_name: str = "forge-shakespeare"


class ReplicaError(Exception):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class Cluster:
    def __init__(self, cfg: ClusterConfig):
        self.cfg = cfg
        self.registry = Registry(cfg.registry)
        self.metrics = MetricsStore()
        self.subscribers: set[asyncio.Queue] = set()
        self.recent: deque = deque(maxlen=300)
        self.pool = ReplicaPool(self.registry, cfg.base_port, cfg.threads_per_replica, cfg.num_blocks,
                                cfg.log_dir, on_event=self.emit)
        self.router = Router(cfg.routing)
        self.autoscaler = Autoscaler(self.pool, self.metrics, cfg.policy, on_event=self.emit, enabled=cfg.autoscale)
        self.rollout = RolloutController(self.registry, self.pool, self.metrics, cfg.rules, on_event=self.emit)
        self.loadgen = LoadGenerator(f"http://127.0.0.1:{cfg.port}")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(connect=2.0, read=60.0, write=10.0, pool=10.0))
        self._tasks: list[asyncio.Task] = []
        self._quality_cache: dict = {}
        self._quality_t = 0.0

    # ------------------------------------------------------------- events
    def emit(self, ev: dict) -> None:
        ev.setdefault("t", time.time())
        if ev["type"] not in ("tick", "req"):
            self.recent.append(ev)
        for q in list(self.subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)

    # ---------------------------------------------------------- lifecycle
    async def start(self) -> None:
        stable = self.registry.stable
        for _ in range(self.cfg.policy.min_replicas):
            self.pool.spawn(stable, reason="initial capacity")
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self.pool.health_loop()), loop.create_task(self._control_loop())]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self.loadgen.close()
        await self.pool.shutdown()
        await self.client.aclose()

    async def _control_loop(self) -> None:
        while True:
            try:
                self.rollout.tick()
                if self.rollout.state != "promoting":
                    self.autoscaler.tick(self.registry.stable)
                self.emit({"type": "tick", "state": self.snapshot(quality=False)})
            except Exception as exc:  # the control loop must survive anything
                self.emit({"type": "error", "message": f"control loop: {exc!r}"})
            await asyncio.sleep(0.5)

    # -------------------------------------------------------------- proxy
    async def run_request(self, prompt: str, sampling: dict, model_field: str | None, out: asyncio.Queue) -> None:
        """Serve one request with failover. Puts ('delta', text) then ('done', info) on `out`."""
        version = self.rollout.pick_version()
        if model_field and not self.registry.versions.get(version, {}).get("adapters_dir"):
            version = self.registry.stable  # adapter requests stay on versions that have adapters
        rec = RequestRecord(t_start=time.time(), version=version, adapter=model_field)
        self.metrics.add(rec)
        rid = uuid.uuid4().hex[:8]
        key = prefix_key(prompt)
        max_tokens = sampling.get("max_tokens", 128)
        text, tokens, finish, exclude = "", 0, None, set()
        deadline = time.time() + 45
        while True:
            cands = self.pool.ready(version) or self.pool.ready(self.registry.stable) or self.pool.ready()
            rep = self.router.choose(cands, key, exclude)
            if rep is None:
                if time.time() > deadline:
                    rec.status, rec.t_end = "no_replica", time.time()
                    await out.put(("error", 503, "no healthy replica available"))
                    self.emit({"type": "req", "event": "end", "id": rid, "ok": False, "version": version})
                    return
                if exclude and not [r for r in cands if r.id not in exclude]:
                    exclude.clear()  # every candidate failed once: let them try again
                await asyncio.sleep(0.25)
                continue
            rec.replica, rec.version = rep.id, rep.version
            if not text:
                self.emit({"type": "req", "event": "start", "id": rid, "version": rep.version, "replica": rep.id})
            body = {**sampling, "prompt": prompt + text, "max_tokens": max(1, max_tokens - tokens), "stream": True}
            if model_field:
                body["model"] = model_field
            rep.inflight += 1
            tokens_before = tokens  # (approximate) tokens produced by earlier, failed attempts
            try:
                usage = None
                async with self.client.stream("POST", rep.url + "/v1/completions", json=body) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode(errors="replace")[:300]
                        raise ReplicaError(f"HTTP {r.status_code}: {detail}", r.status_code)
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        ch = chunk["choices"][0]
                        if ch.get("text"):
                            if rec.t_first is None:
                                rec.t_first = time.time()
                            text += ch["text"]
                            tokens += 1
                            await out.put(("delta", ch["text"]))
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                            usage = chunk.get("usage")
                if finish is None:
                    raise ReplicaError("stream ended before the answer finished")
                rep.served += 1
                rec.ok, rec.status, rec.finish_reason, rec.t_end = True, "ok", finish, time.time()
                rec.text = text
                # exact count from the replica that finished, plus what earlier attempts streamed
                rec.tokens = tokens_before + (usage or {}).get("completion_tokens", tokens - tokens_before)
                await out.put(("done", {"finish_reason": finish, "replica": rep.id, "version": rep.version,
                                        "failovers": rec.failovers, "completion_tokens": rec.tokens,
                                        "prompt_tokens": (usage or {}).get("prompt_tokens", 0)}))
                self.emit({"type": "req", "event": "end", "id": rid, "ok": True, "version": rep.version,
                           "replica": rep.id, "ttft_ms": round((rec.ttft or 0) * 1000), "failovers": rec.failovers})
                return
            except (httpx.HTTPError, ReplicaError, json.JSONDecodeError, KeyError) as exc:
                status = getattr(exc, "status", None)
                if status is not None and 400 <= status < 500:  # the request itself is bad: don't retry
                    rec.status, rec.t_end = "client_error", time.time()
                    await out.put(("error", status, str(exc)))
                    return
                rep.errors += 1
                # record the failed attempt against the replica that failed
                self.metrics.add(RequestRecord(t_start=rec.t_start, version=rep.version, replica=rep.id,
                                               t_end=time.time(), ok=False, status="error"))
                exclude.add(rep.id)
                rec.failovers += 1
                self.emit({"type": "failover", "id": rid, "from": rep.id, "version": rep.version,
                           "why": str(exc)[:160], "chars_so_far": len(text)})
                if rec.failovers > 4:
                    rec.status, rec.t_end = "error", time.time()
                    await out.put(("error", 502, f"gave up after {rec.failovers} failovers: {exc}"))
                    return
            finally:
                rep.inflight -= 1

    # ------------------------------------------------------------ snapshot
    def snapshot(self, quality: bool = True) -> dict:
        versions = sorted({r.version for r in self.pool.replicas.values()} | set(self.rollout.weights))
        now = time.time()
        if quality and now - self._quality_t > 2:
            self._quality_cache = {v: self.metrics.stats(seconds=30, version=v, with_quality=True).get("quality")
                                   for v in versions}
            self._quality_t = now
        per_version = {}
        for v in versions:
            st = self.metrics.stats(seconds=20, version=v)
            st["quality"] = self._quality_cache.get(v)
            st["weight"] = self.rollout.weights.get(v, 0.0)
            st["description"] = self.registry.versions.get(v, {}).get("description", "")
            per_version[v] = st
        return {
            "t": now,
            "stable": self.registry.stable,
            "replicas": [r.summary() for r in self.pool.replicas.values()],
            "versions": per_version,
            "all": self.metrics.stats(seconds=20),
            "rollout": self.rollout.status(),
            "autoscaler": self.autoscaler.state(),
            "load": self.loadgen.status(),
            "routing": {"policy": self.router.policy, "affinity_hits": self.router.affinity_hits,
                        "affinity_misses": self.router.affinity_misses},
            "registry": {v: {"description": s.get("description", ""), "available": self.registry.available(v),
                             "offline_quality": self.registry.offline_quality(v)}
                         for v, s in self.registry.versions.items()},
        }
