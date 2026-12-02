"""OpenAI-compatible HTTP server.

Endpoints
  GET  /v1/models
  POST /v1/completions        (stream or not)
  POST /v1/chat/completions   (stream or not)

Run:  python -m forge.server --model checkpoints/main --draft checkpoints/draft
Then point any OpenAI client at http://localhost:8000/v1 (any API key works).

See docs/09-server.md.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..engine import LLMEngine, SamplingParams
from .runner import EngineRunner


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
def create_app(engine: LLMEngine, model_name: str = "forge-shakespeare") -> FastAPI:
    runner = EngineRunner(engine)

    @asynccontextmanager
    async def lifespan(_app):
        runner.start()
        yield
        runner.stop()

    app = FastAPI(title="Forge", version="0.1.0", lifespan=lifespan)
    app.state.runner = runner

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
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "forge",
                                             "created": int(time.time())}]}

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        prompts = body.prompt if isinstance(body.prompt, list) else [body.prompt]
        if body.stream and len(prompts) != 1:
            raise HTTPException(400, "streaming supports a single prompt")
        created = int(time.time())
        base_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        if body.stream:
            rid = base_id
            q = runner.submit(prompts[0], make_params(body), rid)

            def chunk(delta):
                return {"id": base_id, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{"index": 0, "text": delta, "finish_reason": None, "logprobs": None}]}

            def final(seq):
                return {"id": base_id, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": seq.finish_reason, "logprobs": None}],
                        "usage": usage(seq)}

            return StreamingResponse(sse(q, request, rid, chunk, final), media_type="text/event-stream")

        queues = [runner.submit(p, make_params(body), f"{base_id}-{i}") for i, p in enumerate(prompts)]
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
        q = runner.submit(prompt, make_params(body), rid)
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

    return app
