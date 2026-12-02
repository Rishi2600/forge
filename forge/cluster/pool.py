"""Replica pool: starts, health-checks, drains and kills replica processes.

Each replica is an ordinary `python -m forge.server` process on its own port.

Lifecycle:  starting -> ready -> draining -> stopped
                  \\        \\
                   +--------+--> dead   (crashed, killed, or stopped answering)

  - starting: process launched, model loading; receives no traffic yet
  - ready:    passed a health check; the router may send it requests
  - draining: no NEW requests; it finishes its in-flight ones, then exits.
              This is how replicas leave without dropping anyone's answer.
  - dead:     the health loop noticed the process is gone; in-flight requests
              are retried elsewhere by the gateway (failover)

See docs/15-cluster.md.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from .registry import Registry

REPO_ROOT = Path(__file__).resolve().parents[2]


def free_port(start: int, taken: set[int] = frozenset()) -> int:
    """First port from `start` that nothing is bound to and no replica was promised.

    Being bindable right now is not enough: a replica binds its port a few
    seconds after it is spawned (it loads torch first), so the port of a
    replica that is still starting looks free. `taken` holds those ports.
    """
    for port in range(start, start + 500):
        if port in taken:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


@dataclass
class Replica:
    id: str
    version: str
    port: int
    proc: subprocess.Popen | None
    state: str = "starting"
    started_at: float = field(default_factory=time.time)
    ready_at: float | None = None
    inflight: int = 0  # tracked by the gateway
    served: int = 0
    errors: int = 0
    health_failures: int = 0
    engine: dict = field(default_factory=dict)  # last /api/state "live" block
    log_path: str | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def summary(self) -> dict:
        e = self.engine
        return {"id": self.id, "version": self.version, "port": self.port, "state": self.state,
                "inflight": self.inflight, "served": self.served, "errors": self.errors,
                "uptime": round(time.time() - (self.ready_at or self.started_at), 1),
                "running": e.get("running", 0), "waiting": e.get("waiting", 0),
                "kv_used": e.get("kv_used", 0), "kv_total": e.get("kv_total", 0),
                "gen_tps": e.get("gen_tps", 0.0), "prefix_hit_rate": e.get("prefix_hit_rate", 0.0),
                "spec_accept_rate": e.get("spec_accept_rate", 0.0)}


class ReplicaPool:
    def __init__(self, registry: Registry, base_port: int = 8100, threads: int = 1,
                 num_blocks: int = 160, log_dir: str | Path = "logs/replicas",
                 on_event: Callable[[dict], None] | None = None, python: str = sys.executable):
        self.registry = registry
        self.base_port = base_port
        self.threads = threads
        self.num_blocks = num_blocks
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.on_event = on_event or (lambda e: None)
        self.python = python
        self.replicas: dict[str, Replica] = {}
        self._ids = itertools.count(1)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(2.0))
        self._closing = False

    # ------------------------------------------------------------ queries
    def by_state(self, state: str, version: str | None = None) -> list[Replica]:
        return [r for r in self.replicas.values() if r.state == state and (version is None or r.version == version)]

    def ready(self, version: str | None = None) -> list[Replica]:
        return self.by_state("ready", version)

    def alive(self, version: str | None = None) -> list[Replica]:
        """Replicas that count towards capacity: starting or ready."""
        return [r for r in self.replicas.values() if r.state in ("starting", "ready")
                and (version is None or r.version == version)]

    def live_list(self) -> list[Replica]:
        return [r for r in self.replicas.values() if r.state not in ("stopped",)
                or time.time() - r.started_at < 2]

    def ports_in_use(self) -> set[int]:
        """Ports promised to replicas whose process may still hold (or not yet hold) them."""
        return {r.port for r in self.replicas.values() if r.state in ("starting", "ready", "draining")}

    # ---------------------------------------------------------- lifecycle
    def spawn(self, version: str, reason: str = "") -> Replica:
        spec = self.registry.get(version)
        rid = f"r{next(self._ids)}"
        port = free_port(self.base_port + len(self.replicas), self.ports_in_use())
        cmd = [self.python, "-m", "forge.server", "--model", spec["checkpoint"], "--port", str(port),
               "--replica-id", rid, "--version", version, "--threads", str(self.threads),
               "--num-blocks", str(self.num_blocks)]
        if spec.get("draft"):
            cmd += ["--draft", spec["draft"]]
        if spec.get("adapters_dir") and Path(REPO_ROOT, spec["adapters_dir"]).exists():
            cmd += ["--adapters-dir", spec["adapters_dir"]]
        faults = spec.get("faults", {})
        if faults.get("latency_ms"):
            cmd += ["--fault-latency-ms", str(faults["latency_ms"])]
        if faults.get("error_rate"):
            cmd += ["--fault-error-rate", str(faults["error_rate"])]
        log_path = self.log_dir / f"{rid}-{version}.log"
        env = {**os.environ, "OMP_NUM_THREADS": str(self.threads), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
        rep = Replica(rid, version, port, proc, log_path=str(log_path))
        self.replicas[rid] = rep
        self.on_event({"type": "replica", "event": "spawn", "replica": rep.summary(), "reason": reason})
        return rep

    def drain(self, rep: Replica, reason: str = "") -> None:
        if rep.state not in ("starting", "ready"):
            return
        rep.state = "draining"
        self.on_event({"type": "replica", "event": "draining", "replica": rep.summary(), "reason": reason})
        asyncio.get_event_loop().create_task(self._finish_drain(rep))

    async def _finish_drain(self, rep: Replica, max_wait: float = 60.0) -> None:
        t0 = time.time()
        while rep.inflight > 0 and time.time() - t0 < max_wait and rep.state == "draining":
            await asyncio.sleep(0.2)
        self._terminate(rep)
        if rep.state == "draining":
            rep.state = "stopped"
            self.on_event({"type": "replica", "event": "stopped", "replica": rep.summary()})

    def kill(self, rep: Replica) -> None:
        """Chaos: SIGKILL with no warning. The health loop will notice."""
        if rep.proc and rep.proc.poll() is None:
            rep.proc.kill()
        self.on_event({"type": "replica", "event": "killed", "replica": rep.summary()})

    def _terminate(self, rep: Replica) -> None:
        if rep.proc and rep.proc.poll() is None:
            rep.proc.terminate()
            try:
                rep.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rep.proc.kill()

    def mark_dead(self, rep: Replica, why: str) -> None:
        if rep.state in ("dead", "stopped"):
            return
        rep.state = "dead"
        self._terminate(rep)
        self.on_event({"type": "replica", "event": "dead", "replica": rep.summary(), "reason": why})

    async def health_loop(self, interval: float = 0.5) -> None:
        while not self._closing:
            await asyncio.gather(*(self._check(r) for r in list(self.replicas.values())
                                   if r.state in ("starting", "ready", "draining")), return_exceptions=True)
            # forget long-stopped replicas so the list stays readable
            for rid, r in list(self.replicas.items()):
                if r.state in ("stopped", "dead") and time.time() - (r.ready_at or r.started_at) > 120:
                    del self.replicas[rid]
            await asyncio.sleep(interval)

    async def _check(self, rep: Replica) -> None:
        if rep.proc is not None and rep.proc.poll() is not None:
            if rep.state == "draining":
                rep.state = "stopped"
                self.on_event({"type": "replica", "event": "stopped", "replica": rep.summary()})
            else:
                self.mark_dead(rep, f"process exited with code {rep.proc.returncode}")
            return
        try:
            r = await self._client.get(rep.url + "/api/state")
            r.raise_for_status()
            state = r.json()
            # whoever answers must be this replica: if its own process failed to
            # bind the port, another replica may be the one listening there
            answering = (state.get("replica") or {}).get("id")
            if answering != rep.id:
                raise RuntimeError(f"port {rep.port} is answered by {answering!r}, not {rep.id!r}")
            rep.engine = state["live"]
            rep.engine["kv_total"] = state["engine"]["num_blocks"]
            rep.health_failures = 0
            if rep.state == "starting":
                rep.state = "ready"
                rep.ready_at = time.time()
                self.on_event({"type": "replica", "event": "ready", "replica": rep.summary(),
                               "startup_s": round(rep.ready_at - rep.started_at, 1)})
        except Exception:
            rep.health_failures += 1
            limit = 120 if rep.state == "starting" else 4  # loading torch + model takes a few seconds
            if rep.health_failures > limit:
                self.mark_dead(rep, "stopped answering health checks")

    async def set_faults(self, rep: Replica, latency_ms: float | None = None, error_rate: float | None = None) -> None:
        body = {}
        if latency_ms is not None:
            body["fault_latency_ms"] = latency_ms
        if error_rate is not None:
            body["fault_error_rate"] = error_rate
        await self._client.post(rep.url + "/api/config", json=body)

    async def shutdown(self) -> None:
        self._closing = True
        for r in self.replicas.values():
            self._terminate(r)
        await self._client.aclose()
