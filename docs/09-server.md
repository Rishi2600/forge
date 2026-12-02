# 09. The OpenAI-compatible server and the live console

**In one sentence:** Forge speaks the same HTTP API as OpenAI, so existing
apps and SDKs work with it, and it streams its internal events to a live
console.

**Code:** `forge/server/app.py`, `forge/server/runner.py`, `console/`

## Start it

```bash
python -m forge.server --model checkpoints/main --draft checkpoints/draft
# console: http://127.0.0.1:8000     API: http://127.0.0.1:8000/v1
```

Useful flags: `--spec-k 2` (draft tokens per step; default 2, the best measured on CPU), `--quantize int8`,
`--num-blocks 192`, `--block-size 16`, `--max-batched-tokens 256`,
`--no-prefix-caching`, `--step-delay-ms 80` (slow motion for watching),
`--adapters-dir checkpoints/adapters` (serve LoRA adapters, doc 13),
`--threads 4` (CPU threads). Used by the cluster: `--replica-id`,
`--version`, and fault injection `--fault-latency-ms` / `--fault-error-rate`
for testing rollbacks (doc 17).

## Endpoints

| endpoint | what |
|---|---|
| `GET /v1/models` | lists the model and its LoRA adapters (`forge-shakespeare:<adapter>`) |
| `GET /healthz` | liveness check used by the cluster |
| `POST /v1/completions` | text completion; `stream: true` for server-sent events |
| `POST /v1/chat/completions` | chat; messages become "speeches" separated by `<\|eos\|>`, the reply is the next speech |
| `GET /metrics` | Prometheus-format numbers |
| `GET /api/state` | config and live stats |
| `POST /api/config` | change `spec_k`, `step_delay_ms`, `paused` at runtime |
| `POST /api/load` | fire a burst of demo requests |
| `WS /ws/events` | live engine events (what the console draws) |

## Use it from the OpenAI Python SDK

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="anything")
stream = client.completions.create(model="forge-shakespeare", prompt="JULIET:\n",
                                   max_tokens=80, stream=True)
for chunk in stream:
    print(chunk.choices[0].text, end="", flush=True)
```

Or curl:

```bash
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "First Citizen:\nSpeak, speak."}],
  "max_tokens": 60, "stream": true}'
```

## How the engine and the web server cooperate

`engine.step()` is ordinary blocking PyTorch code, and a web server must
never block. So `EngineRunner` runs the engine loop on its own **thread**:

```
HTTP handler --(command queue)--> engine thread --(per-request asyncio queue)--> HTTP handler
                                       |
                                       +--(event bus)--> every console WebSocket
```

Only the engine thread ever touches the engine, so no locks are needed.
Requests whose client disconnects mid-stream are aborted, and their memory is
freed right away.

## The console

The console is a three.js page (`console/`) with no build step and no CDN:
three.js is vendored in `console/vendor/`.

- **KV cache field**: one glowing block per KV-cache block. Colour = owning
  request, cream = shared prefix, teal = cached and reusable. Hover a block
  for details.
- **Requests**: phase (prefill/decode/spec), progress, live text, cached
  tokens, preemptions.
- **Batch timeline**: one column per engine step. Watch continuous batching
  happen.
- **Speculative decoding**: draft guesses accepted (green) or rejected (red).
- Every panel has a **?** with a plain-language explanation.
- **Controls**: send traffic, toggle speculation, slow motion, pause.
- **Playground**: stream from the real `/v1/completions` endpoint.

## Check yourself

1. Why would calling `engine.step()` directly inside an `async def` handler
   freeze every other request?
2. What does the server do with a request whose client closes the connection
   halfway through streaming?
