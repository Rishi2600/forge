"""End-to-end: a real gateway and real replica processes (tiny models).

Covers serving through the gateway, mid-stream failover after killing a
replica, self-healing, an automatic rollback of a failing canary (with every
client request still succeeding), and the promotion of a healthy canary.
Takes about a minute: each replica is a separate Python process.
"""

import json
import random
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import torch
import uvicorn

from forge.cluster.autoscaler import ScalePolicy
from forge.cluster.gateway import ClusterConfig, create_cluster_app
from forge.cluster.rollout import GateRules
from forge.tokenizer import Tokenizer
from forge.weights import save_checkpoint
from tests.conftest import make_model
from tests.test_tokenizer_blocks import TEXT


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout=90, every=0.25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(every)
    return False


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    d = tmp_path_factory.mktemp("cluster")
    tok = Tokenizer.train(TEXT, 300)
    for name, seed in (("v1", 0), ("v2", 1)):
        save_checkpoint(make_model(vocab=tok.vocab_size, seed=seed, dtype=torch.float32), tok, d / name)
    registry = {"stable": "v1", "versions": {
        "v1": {"checkpoint": str(d / "v1")},
        "v2": {"checkpoint": str(d / "v2")},
        "v2-err": {"checkpoint": str(d / "v2"), "faults": {"error_rate": 1.0}},
    }}
    (d / "registry.json").write_text(json.dumps(registry))
    port = free_port()
    # replica ports stay below the OS's ephemeral range (Linux 32768+, macOS and
    # Windows 49152+): ports up there are also handed to outgoing connections,
    # which can take a replica's port in the seconds before the replica binds it
    base_port = random.randrange(20000, 30000)
    cfg = ClusterConfig(port=port, registry=str(d / "registry.json"), base_port=base_port, num_blocks=64,
                        autoscale=False, log_dir=str(d / "logs"),
                        policy=ScalePolicy(min_replicas=2, max_replicas=3),
                        rules=GateRules(stages=(0.5, 1.0), stage_s=2.0, min_requests=4, quality_drop=1.0,
                                        ttft_slack_ms=2000, fast_fail_min_requests=4))
    app = create_cluster_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    c = httpx.Client(base_url=base, timeout=60)
    assert wait_for(lambda: _ready(c) >= 2), "replicas did not become ready"
    yield c, app.state.cluster
    server.should_exit = True
    th.join(timeout=15)


def _ready(c, version=None):
    try:
        reps = c.get("/cluster/state").json()["replicas"]
    except httpx.HTTPError:
        return 0
    return sum(r["state"] == "ready" and (version is None or r["version"] == version) for r in reps)


def complete(c, n=8, **kw):
    r = c.post("/v1/completions", json={"prompt": "First Citizen:\n", "max_tokens": n, "temperature": 0,
                                        "ignore_eos": True, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_serves_through_gateway(cluster):
    c, _ = cluster
    body = complete(c, 8)
    assert body["usage"]["completion_tokens"] == 8
    assert body["forge"]["version"] == "v1" and body["forge"]["replica"]
    pieces = []
    with c.stream("POST", "/v1/completions", json={"prompt": "All:\n", "max_tokens": 6, "temperature": 0,
                                                    "ignore_eos": True, "stream": True}) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line[6:] != "[DONE]":
                pieces.append(json.loads(line[6:]))
    assert pieces[-1]["choices"][0]["finish_reason"] == "length"


def test_mid_stream_failover_and_self_heal(cluster):
    c, cl = cluster
    for rep in cl.pool.ready():  # slow replicas down so we can kill one mid-answer
        httpx.post(rep.url + "/api/config", json={"step_delay_ms": 25})
    body = {"prompt": "Speak, speak.\n", "max_tokens": 120, "temperature": 0, "ignore_eos": True, "stream": True}
    text, final, killed = [], None, []

    def kill_serving_replica():  # ~0.8 s into a ~3 s answer
        serving = [r for r in cl.pool.ready() if r.inflight > 0]
        if serving:
            killed.append(c.post("/cluster/kill", json={"replica_id": serving[0].id}).json()["killed"])

    timer = threading.Timer(0.8, kill_serving_replica)
    timer.start()
    with c.stream("POST", "/v1/completions", json=body) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                pytest.fail(chunk["error"])
            text.append(chunk["choices"][0]["text"])
            if chunk["choices"][0]["finish_reason"]:
                final = chunk
    timer.join()
    killed = killed[0] if killed else None
    assert killed is not None
    assert final["choices"][0]["finish_reason"] == "length"
    assert final["forge"]["failovers"] >= 1 and final["forge"]["replica"] != killed
    assert len("".join(text)) > 0
    # self-healing: the autoscaler restores min_replicas even with autoscaling off
    assert wait_for(lambda: _ready(c) >= 2), "dead replica was not replaced"
    for rep in cl.pool.ready():
        httpx.post(rep.url + "/api/config", json={"step_delay_ms": 0})


def test_failing_canary_is_rolled_back_without_client_errors(cluster):
    c, cl = cluster
    assert c.post("/cluster/rollout", json={"version": "v2-err"}).status_code == 200
    assert wait_for(lambda: cl.rollout.state == "canary"), "canary never started"
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda _: complete(c, 4), range(30)))
    assert all(r["usage"]["completion_tokens"] == 4 for r in results), "failover should hide canary errors"
    assert wait_for(lambda: cl.rollout.state == "idle", timeout=30)
    last = cl.rollout.history[-1]
    assert last["outcome"] == "rolled_back", last
    assert cl.registry.stable == "v1"
    assert wait_for(lambda: _ready(c, "v2-err") == 0, timeout=30)


def test_healthy_canary_is_promoted(cluster):
    c, cl = cluster
    assert c.post("/cluster/rollout", json={"version": "v2"}).status_code == 200
    stop = threading.Event()

    def traffic():
        while not stop.is_set():
            try:
                complete(c, 4)
            except Exception:
                pass

    threads = [threading.Thread(target=traffic, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        ok = wait_for(lambda: cl.registry.stable == "v2" and cl.rollout.state == "idle", timeout=120)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=10)
    assert ok, cl.rollout.status()
    assert cl.rollout.history[-1]["outcome"] == "promoted"
    assert wait_for(lambda: _ready(c, "v1") == 0 and _ready(c, "v2") >= 1, timeout=60)
    assert complete(c, 3)["forge"]["version"] == "v2"
