"""OpenAI-compatible HTTP server + live console backend.

Endpoints
  GET  /v1/models
  POST /v1/completions        (stream or not)
  POST /v1/chat/completions   (stream or not)
  GET  /metrics               Prometheus text format
  GET  /api/state             engine config + live numbers (console boot)
  POST /api/config            change speculation / slow motion / pause at runtime
  POST /api/load              fire a burst of demo requests (console "traffic" button)
  WS   /ws/events             live engine event stream for the console
  GET  /                      the console itself

Run:  python -m forge.server --model checkpoints/main --draft checkpoints/draft
Then point any OpenAI client at http://localhost:8000/v1 (any API key works).

See docs/09-server.md.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..engine import LLMEngine, SamplingParams
from .runner import EngineRunner

CONSOLE_DIR = Path(__file__).resolve().parents[2] / "console"


# ---------------------------------------------------------------- request bodies
class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | list[str] = ""
    max_tokens: int = Field(128, ge=1, le=4096)
    temperature: float = Field(0.8, ge=0.0, le=5.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    ignore_eos: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(128, ge=1, le=4096)
    temperature: float = Field(0.8, ge=0.0, le=5.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False


class ConfigUpdate(BaseModel):
    spec_k: int | None = Field(None, ge=0, le=8)
    step_delay_ms: float | None = Field(None, ge=0, le=2000)
    paused: bool | None = None
    fault_latency_ms: float | None = Field(None, ge=0, le=10000)
    fault_error_rate: float | None = Field(None, ge=0, le=1)


class LoadRequest(BaseModel):
    n: int = Field(12, ge=1, le=200)
    max_tokens: int = Field(96, ge=1, le=512)
    shared_prefix: bool = True
    temperature: float = 0.8


def _stops(stop) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else list(stop)


def chat_to_prompt(messages: list[ChatMessage]) -> str:
    """Forge's demo model was trained on play scripts where speeches are
    separated by <|eos|>. A chat becomes a script: each message is a speech,
    and the model's reply is the next speech. System messages are prepended
    as plain context. (A real chat model would use its own chat template.)
    """
    parts = []
    for m in messages:
        text = m.content.strip()
        if text:
            parts.append(text + "\n")
    return "<|eos|>".join(parts) + "<|eos|>"


# ------------------------------------------------------------------------ app
def create_app(engine: LLMEngine, model_name: str = "forge-shakespeare", demo_prompts: list[str] | None = None,
               replica: dict | None = None, faults: dict | None = None) -> FastAPI:
    """replica: identity when run inside Forge Cluster ({"id", "version"}).
    faults: fault injection for testing rollbacks ({"latency_ms", "error_rate"})."""
    runner = EngineRunner(engine)
    replica = replica or {}
    faults = faults or {}

    @asynccontextmanager
    async def lifespan(_app):
        runner.start()
        yield
        runner.stop()

    app = FastAPI(title="Forge", version="0.1.0", lifespan=lifespan)
    app.state.runner = runner
    app.state.faults = faults

    @app.middleware("http")
    async def inject_faults(request: Request, call_next):
        if request.url.path.startswith("/v1/") and request.method == "POST":
            f = app.state.faults
            if f.get("latency_ms"):
                await asyncio.sleep(f["latency_ms"] / 1000)
            if f.get("error_rate") and random.random() < f["error_rate"]:
                return JSONResponse({"error": {"message": "injected fault", "type": "server_error"}}, status_code=500)
        return await call_next(request)

    def resolve_adapter(model_field: str | None) -> str | None:
        """'forge-shakespeare' -> base model; 'forge-shakespeare:tempest' or 'tempest' -> adapter."""
        if not model_field or model_field == model_name:
            return None
        name = model_field.split(":", 1)[1] if ":" in model_field else model_field
        if name in engine.adapters:
            return name
        raise HTTPException(404, f"model {model_field!r} not found; available: "
                                 f"{[model_name] + [f'{model_name}:{a}' for a in sorted(engine.adapters)]}")

    demo_prompts = demo_prompts or ["ROMEO:\n", "JULIET:\n", "First Citizen:\n", "KING RICHARD III:\n"]

    # -- helpers ---------------------------------------------------------
    def make_params(body) -> SamplingParams:
        return SamplingParams(max_tokens=body.max_tokens, temperature=body.temperature,
                              top_p=body.top_p, top_k=body.top_k, seed=body.seed,
                              stop=_stops(body.stop), ignore_eos=getattr(body, "ignore_eos", False))

    async def collect(q: asyncio.Queue):
        """Wait for a request to finish; returns (seq, full_text)."""
        text, seq = [], None
        while True:
            item = await q.get()
            if item[0] == "start":
                seq = item[1]
                continue
            _, seq, delta, finished = item
            text.append(delta)
            if finished:
                return seq, "".join(text)

    def usage(seq) -> dict:
        return {"prompt_tokens": seq.prompt_len, "completion_tokens": seq.num_output,
                "total_tokens": seq.prompt_len + seq.num_output,
                "prompt_tokens_details": {"cached_tokens": seq.cached_tokens}}

    async def sse(q: asyncio.Queue, request: Request, rid: str, make_chunk, final_chunk):
        seq = None
        try:
            while True:
                if await request.is_disconnected():
                    runner.abort(rid)
                    return
                try:
                    item = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if item[0] == "start":
                    seq = item[1]
                    continue
                _, seq, delta, finished = item
                if delta:
                    yield f"data: {json.dumps(make_chunk(delta))}\n\n"
                if finished:
                    yield f"data: {json.dumps(final_chunk(seq))}\n\n"
                    yield "data: [DONE]\n\n"
                    return
        except asyncio.CancelledError:
            runner.abort(rid)
            raise

    # -- OpenAI-compatible API -------------------------------------------
    @app.get("/v1/models")
    async def models():
        ids = [model_name] + [f"{model_name}:{a}" for a in sorted(engine.adapters)]
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "forge",
                                             "created": int(time.time()), "parent": model_name if ":" in i else None}
                                            for i in ids]}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "replica": replica, "running": len(engine.scheduler.running),
                "waiting": len(engine.scheduler.waiting)}

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        prompts = body.prompt if isinstance(body.prompt, list) else [body.prompt]
        if body.stream and len(prompts) != 1:
            raise HTTPException(400, "streaming supports a single prompt")
        created = int(time.time())
        base_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        adapter = resolve_adapter(body.model)
        if body.stream:
            rid = base_id
            q = runner.submit(prompts[0], make_params(body), rid, adapter)

            def chunk(delta):
                return {"id": base_id, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{"index": 0, "text": delta, "finish_reason": None, "logprobs": None}]}

            def final(seq):
                return {"id": base_id, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": seq.finish_reason, "logprobs": None}],
                        "usage": usage(seq)}

            return StreamingResponse(sse(q, request, rid, chunk, final), media_type="text/event-stream")

        queues = [runner.submit(p, make_params(body), f"{base_id}-{i}", adapter) for i, p in enumerate(prompts)]
        results = await asyncio.gather(*(collect(q) for q in queues))
        choices, total = [], {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for i, (seq, text) in enumerate(results):
            choices.append({"index": i, "text": text, "finish_reason": seq.finish_reason, "logprobs": None})
            u = usage(seq)
            for k in total:
                total[k] += u[k]
        return {"id": base_id, "object": "text_completion", "created": created, "model": model_name,
                "choices": choices, "usage": total}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        prompt = chat_to_prompt(body.messages)
        created = int(time.time())
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        q = runner.submit(prompt, make_params(body), rid, resolve_adapter(body.model))
        if body.stream:
            first = {"sent": False}

            def chunk(delta):
                d = {"content": delta}
                if not first["sent"]:
                    d["role"] = "assistant"
                    first["sent"] = True
                return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": d, "finish_reason": None}]}

            def final(seq):
                return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": seq.finish_reason}],
                        "usage": usage(seq)}

            return StreamingResponse(sse(q, request, rid, chunk, final), media_type="text/event-stream")
        seq, text = await collect(q)
        return {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": seq.finish_reason}],
                "usage": usage(seq)}

    # -- observability ---------------------------------------------------
    def state() -> dict:
        e = engine
        gen_tps, proc_tps = e.metrics.throughput()
        return {
            "model": model_name,
            "replica": replica,
            "faults": app.state.faults,
            "adapters": sorted(e.adapters),
            "model_config": e.model.cfg.to_dict(),
            "params": e.model.num_params(),
            "draft": e.draft.cfg.to_dict() if e.draft is not None else None,
            "engine": {"num_blocks": e.cfg.num_blocks, "block_size": e.cfg.block_size,
                       "max_batched_tokens": e.cfg.max_batched_tokens, "max_num_seqs": e.cfg.max_num_seqs,
                       "prefix_caching": e.cfg.enable_prefix_caching, "spec_k": e.cfg.spec_k,
                       "kv_cache_mb": round(e.cache.bytes() / 2**20, 2)},
            "live": {"running": len(e.scheduler.running), "waiting": len(e.scheduler.waiting),
                     "kv_used": e.bm.num_used, "gen_tps": round(gen_tps, 1), "proc_tps": round(proc_tps, 1),
                     "steps": e.metrics.steps, "generated_tokens": e.metrics.generated_tokens,
                     "finished": e.metrics.finished, "preemptions": e.scheduler.total_preemptions,
                     "prefix_hit_rate": round(e.prefix_hit_rate(), 3),
                     "spec_accept_rate": round(e.spec_accept_rate(), 3)},
            "runner": {"step_delay_ms": runner.step_delay * 1000, "paused": runner.paused},
        }

    @app.get("/api/state")
    async def api_state():
        return state()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        s = state()["live"]
        lines = []
        for k, v in s.items():
            lines.append(f"# TYPE forge_{k} gauge")
            lines.append(f"forge_{k} {v}")
        lines.append(f"forge_kv_total {engine.cfg.num_blocks}")
        return "\n".join(lines) + "\n"

    @app.post("/api/config")
    async def api_config(body: ConfigUpdate):
        if body.spec_k is not None and body.spec_k > 0 and engine.draft is None:
            raise HTTPException(400, "no draft model loaded (start with --draft)")

        def apply(e: LLMEngine):
            if body.spec_k is not None:
                if body.spec_k > 0 and e.cfg.spec_k == 0:
                    for seq in e.scheduler.running:  # draft cache is stale: rebuild lazily
                        seq.draft_computed = 0
                e.cfg.spec_k = body.spec_k

        runner.run_on_engine(apply)
        if body.step_delay_ms is not None:
            runner.step_delay = body.step_delay_ms / 1000
        if body.paused is not None:
            runner.paused = body.paused
            runner._wake.set()
        if body.fault_latency_ms is not None:
            app.state.faults["latency_ms"] = body.fault_latency_ms
        if body.fault_error_rate is not None:
            app.state.faults["error_rate"] = body.fault_error_rate
        await asyncio.sleep(0.05)
        return state()

    @app.post("/api/load")
    async def api_load(body: LoadRequest):
        """Fire demo traffic so the console has something to show."""
        preamble = ("Before we proceed any further, hear me speak. You are all resolved "
                    "rather to die than to famish? Resolved. resolved. First, you know "
                    "Caius Marcius is chief enemy to the people.\n")
        rng = random.Random()
        ids = []
        for i in range(body.n):
            head = rng.choice(demo_prompts)
            prompt = (preamble + "<|eos|>" + head) if body.shared_prefix and rng.random() < 0.6 else head
            sp = SamplingParams(max_tokens=rng.randint(max(8, body.max_tokens // 3), body.max_tokens),
                                temperature=body.temperature, top_p=0.95, seed=rng.randrange(1 << 30))
            rid = f"demo-{uuid.uuid4().hex[:10]}"
            q = runner.submit(prompt, sp, rid)
            asyncio.create_task(collect(q))  # drain results in the background
            ids.append(rid)
        return {"submitted": len(ids)}

    # -- console -----------------------------------------------------------
    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()
        q = runner.bus.subscribe(loop)
        try:
            await ws.send_text(json.dumps({"type": "hello", "state": state()}))
            while True:
                ev = await q.get()
                batch = [ev]
                while not q.empty() and len(batch) < 200:  # coalesce bursts into one frame
                    batch.append(q.get_nowait())
                await ws.send_text(json.dumps({"type": "batch", "events": batch}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            runner.bus.unsubscribe(q)

    if CONSOLE_DIR.exists():
        app.mount("/static", StaticFiles(directory=CONSOLE_DIR), name="static")

        @app.get("/", response_class=HTMLResponse)
        async def index():
            return (CONSOLE_DIR / "index.html").read_text()
    else:
        @app.get("/")
        async def index_missing():
            return JSONResponse({"message": "console not found; API is at /v1"})

    return app
