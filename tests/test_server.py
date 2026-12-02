import json

import pytest
from fastapi.testclient import TestClient

from forge.engine import EngineConfig, LLMEngine
from forge.server.app import create_app
from forge.tokenizer import Tokenizer
from tests.conftest import make_model
from tests.test_tokenizer_blocks import TEXT


@pytest.fixture(scope="module")
def client():
    tok = Tokenizer.train(TEXT, 300)
    model = make_model(vocab=tok.vocab_size, dim=32)
    draft = make_model(vocab=tok.vocab_size, dim=16, layers=1, heads=2, kv_heads=1, ffn=32, seed=1)
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=64, block_size=8, spec_k=2), draft_model=draft)
    with TestClient(create_app(eng)) as c:
        yield c


def test_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200 and r.json()["data"][0]["id"]


def test_completion_non_stream(client):
    r = client.post("/v1/completions", json={"prompt": "First Citizen:\n", "max_tokens": 12,
                                             "temperature": 0, "ignore_eos": True})
    body = r.json()
    assert r.status_code == 200
    assert body["usage"]["completion_tokens"] == 12
    assert body["choices"][0]["finish_reason"] == "length"
    assert isinstance(body["choices"][0]["text"], str)


def test_completion_batch_prompts(client):
    r = client.post("/v1/completions", json={"prompt": ["All:\n", "Speak"], "max_tokens": 5, "temperature": 0,
                                             "ignore_eos": True})
    assert [c["index"] for c in r.json()["choices"]] == [0, 1]


def test_completion_stream_matches_non_stream(client):
    req = {"prompt": "All:\nSpeak", "max_tokens": 16, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=req).json()["choices"][0]["text"]
    pieces, finish = [], None
    with client.stream("POST", "/v1/completions", json={**req, "stream": True}) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            pieces.append(chunk["choices"][0]["text"])
            finish = chunk["choices"][0]["finish_reason"] or finish
    assert "".join(pieces) == full
    assert finish == "length"


def test_chat_completion(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "First Citizen:\nSpeak, speak."}],
        "max_tokens": 10, "temperature": 0.7, "seed": 3})
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"


def test_metrics_config_and_events(client):
    assert "forge_generated_tokens" in client.get("/metrics").text
    st = client.post("/api/config", json={"spec_k": 0}).json()
    assert st["engine"]["spec_k"] == 0
    st = client.post("/api/config", json={"spec_k": 3}).json()
    assert st["engine"]["spec_k"] == 3
    with client.websocket_connect("/ws/events") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "hello"
        client.post("/v1/completions", json={"prompt": "All:\n", "max_tokens": 4, "temperature": 0,
                                             "ignore_eos": True})
        seen = set()
        for _ in range(20):
            msg = json.loads(ws.receive_text())
            seen |= {e["type"] for e in msg["events"]}
            if "finished" in seen:
                break
        assert {"request", "step", "finished"} <= seen
