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
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..server.app import ChatRequest, CompletionRequest, chat_to_prompt
from .autoscaler import Autoscaler, ScalePolicy
from .loadgen import LoadGenerator, LoadPattern
from .metrics import MetricsStore, RequestRecord
from .pool import REPO_ROOT, ReplicaPool
from .registry import Registry
from .rollout import GateRules, RolloutController
from .router import POLICIES, Router, prefix_key

CONSOLE_DIR = REPO_ROOT / "console"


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


# ------------------------------------------------------------------ API models
class LoadBody(BaseModel):
    pattern: str = Field("spike", pattern="^(off|steady|spike|ramp)$")
    base_rps: float = Field(4.0, ge=0, le=100)
    peak_rps: float = Field(30.0, ge=0, le=200)
    period_s: float = Field(40.0, ge=4, le=600)
    adapters: bool = True


class RolloutBody(BaseModel):
    version: str
    force: bool = False


class KillBody(BaseModel):
    replica_id: str | None = None


class ScaleBody(BaseModel):
    delta: int = Field(1, ge=-4, le=4)


class ConfigBody(BaseModel):
    routing: str | None = None
    autoscale: bool | None = None
    min_replicas: int | None = Field(None, ge=0, le=16)
    max_replicas: int | None = Field(None, ge=1, le=16)


class FaultBody(BaseModel):
    replica_id: str | None = None
    version: str | None = None
    latency_ms: float | None = Field(None, ge=0, le=10000)
    error_rate: float | None = Field(None, ge=0, le=1)


def create_cluster_app(cfg: ClusterConfig) -> FastAPI:
    cluster = Cluster(cfg)

    @asynccontextmanager
    async def lifespan(_app):
        await cluster.start()
        yield
        await cluster.stop()

    app = FastAPI(title="Forge Cluster", lifespan=lifespan)
    app.state.cluster = cluster
    name = cfg.model_name

    def sampling_of(body) -> dict:
        s = {"temperature": body.temperature, "top_p": body.top_p, "top_k": body.top_k,
             "max_tokens": body.max_tokens, "seed": body.seed, "stop": body.stop}
        if getattr(body, "ignore_eos", False):
            s["ignore_eos"] = True
        return {k: v for k, v in s.items() if v is not None}

    async def serve(prompt: str, body, kind: str, request: Request):
        q: asyncio.Queue = asyncio.Queue()
        task = asyncio.get_running_loop().create_task(
            cluster.run_request(prompt, sampling_of(body), body.model if body.model not in (None, name) else None, q))
        created = int(time.time())
        cid = ("chatcmpl-" if kind == "chat" else "cmpl-") + uuid.uuid4().hex[:24]

        def chunk(delta: str | None, finish: str | None = None, first=False) -> dict:
            if kind == "chat":
                d = {} if delta is None else {"content": delta}
                if first:
                    d["role"] = "assistant"
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model or name,
                        "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}
            return {"id": cid, "object": "text_completion", "created": created, "model": body.model or name,
                    "choices": [{"index": 0, "text": delta or "", "finish_reason": finish, "logprobs": None}]}

        def usage(info: dict) -> dict:
            return {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                    "total_tokens": info["prompt_tokens"] + info["completion_tokens"]}

        if body.stream:
            async def gen():
                first = True
                try:
                    while True:
                        item = await q.get()
                        if item[0] == "delta":
                            yield f"data: {json.dumps(chunk(item[1], first=first))}\n\n"
                            first = False
                        elif item[0] == "done":
                            final = chunk(None, item[1]["finish_reason"])
                            final["usage"] = usage(item[1])
                            final["forge"] = {k: item[1][k] for k in ("replica", "version", "failovers")}
                            yield f"data: {json.dumps(final)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                        else:
                            yield f"data: {json.dumps({'error': {'message': item[2], 'code': item[1]}})}\n\n"
                            return
                finally:
                    task.cancel()

            return StreamingResponse(gen(), media_type="text/event-stream")

        text = []
        while True:
            item = await q.get()
            if item[0] == "delta":
                text.append(item[1])
            elif item[0] == "done":
                info = item[1]
                break
            else:
                raise HTTPException(item[1], item[2])
        full = "".join(text)
        if kind == "chat":
            choice = {"index": 0, "message": {"role": "assistant", "content": full}, "finish_reason": info["finish_reason"]}
            obj = "chat.completion"
        else:
            choice = {"index": 0, "text": full, "finish_reason": info["finish_reason"], "logprobs": None}
            obj = "text_completion"
        return {"id": cid, "object": obj, "created": created, "model": body.model or name, "choices": [choice],
                "usage": usage(info), "forge": {k: info[k] for k in ("replica", "version", "failovers")}}

    # -- OpenAI-compatible API ---------------------------------------------
    @app.get("/v1/models")
    async def models():
        ready = cluster.pool.ready(cluster.registry.stable)
        if ready:
            try:
                r = await cluster.client.get(ready[0].url + "/v1/models")
                return r.json()
            except httpx.HTTPError:
                pass
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "forge"}]}

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        if isinstance(body.prompt, list):
            if len(body.prompt) != 1:
                raise HTTPException(400, "the gateway accepts one prompt per request")
            body.prompt = body.prompt[0]
        return await serve(body.prompt, body, "completion", request)

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        return await serve(chat_to_prompt(body.messages), body, "chat", request)

    # -- cluster control -------------------------------------------------------
    @app.get("/cluster/state")
    async def state():
        return cluster.snapshot()

    @app.post("/cluster/load")
    async def load(body: LoadBody):
        adapters = ()
        if body.adapters:
            d = cluster.registry.versions.get(cluster.registry.stable, {}).get("adapters_dir")
            if d and Path(REPO_ROOT, d).exists():
                adapters = tuple(sorted(p.parent.name for p in Path(REPO_ROOT, d).glob("*/adapter_config.json")))
        cluster.loadgen.set(LoadPattern(body.pattern, body.base_rps, body.peak_rps, body.period_s, adapters=adapters))
        cluster.emit({"type": "load", "pattern": body.pattern})
        return cluster.loadgen.status()

    @app.post("/cluster/rollout")
    async def rollout(body: RolloutBody):
        try:
            res = cluster.rollout.start(body.version, body.force)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        if not res["ok"]:
            return JSONResponse(res, status_code=409)
        return res

    @app.post("/cluster/rollback")
    async def rollback():
        if cluster.rollout.state not in ("starting", "canary"):
            raise HTTPException(409, "no rollout in progress")
        cluster.rollout.rollback("manual rollback")
        return {"ok": True}

    @app.post("/cluster/kill")
    async def kill(body: KillBody):
        reps = [r for r in cluster.pool.replicas.values() if r.state == "ready"]
        if body.replica_id:
            reps = [r for r in reps if r.id == body.replica_id]
        if not reps:
            raise HTTPException(404, "no matching ready replica")
        victim = max(reps, key=lambda r: r.inflight)  # the busiest one: the most dramatic failover
        cluster.pool.kill(victim)
        return {"killed": victim.id}

    @app.post("/cluster/scale")
    async def scale(body: ScaleBody):
        stable = cluster.registry.stable
        if body.delta > 0:
            for _ in range(body.delta):
                cluster.pool.spawn(stable, reason="manual scale up")
        else:
            for rep in sorted(cluster.pool.ready(stable), key=lambda r: r.inflight)[: -body.delta]:
                cluster.pool.drain(rep, reason="manual scale down")
        return {"ok": True}

    @app.post("/cluster/config")
    async def config(body: ConfigBody):
        if body.routing is not None:
            if body.routing not in POLICIES:
                raise HTTPException(400, f"routing must be one of {POLICIES}")
            cluster.router.policy = body.routing
        if body.autoscale is not None:
            cluster.autoscaler.enabled = body.autoscale
        if body.min_replicas is not None:
            cluster.autoscaler.policy.min_replicas = body.min_replicas
        if body.max_replicas is not None:
            cluster.autoscaler.policy.max_replicas = body.max_replicas
        return cluster.snapshot(quality=False)

    @app.post("/cluster/fault")
    async def fault(body: FaultBody):
        reps = [r for r in cluster.pool.replicas.values() if r.state == "ready"
                and (body.replica_id is None or r.id == body.replica_id)
                and (body.version is None or r.version == body.version)]
        if not reps:
            raise HTTPException(404, "no matching ready replica")
        for r in reps:
            await cluster.pool.set_faults(r, body.latency_ms, body.error_rate)
        cluster.emit({"type": "fault", "replicas": [r.id for r in reps], "latency_ms": body.latency_ms,
                      "error_rate": body.error_rate})
        return {"replicas": [r.id for r in reps]}

    @app.get("/lab/leaderboard")
    async def leaderboard():
        p = REPO_ROOT / "lab" / "leaderboard.json"
        return json.loads(p.read_text()) if p.exists() else []

    @app.websocket("/cluster/events")
    async def events(ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=3000)
        cluster.subscribers.add(q)
        try:
            await ws.send_text(json.dumps({"type": "hello", "state": cluster.snapshot(), "recent": list(cluster.recent)}))
            while True:
                ev = await q.get()
                batch = [ev]
                while not q.empty() and len(batch) < 300:
                    batch.append(q.get_nowait())
                await ws.send_text(json.dumps({"type": "batch", "events": batch}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            cluster.subscribers.discard(q)

    if (CONSOLE_DIR / "cluster.html").exists():
        app.mount("/static", StaticFiles(directory=CONSOLE_DIR), name="static")

        @app.get("/", response_class=HTMLResponse)
        async def index():
            return (CONSOLE_DIR / "cluster.html").read_text()

    return app
