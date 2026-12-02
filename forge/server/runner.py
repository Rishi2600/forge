"""Runs the engine on its own thread and connects it to async web handlers.

Why a thread: `engine.step()` is plain blocking PyTorch code. The web server
(asyncio) must stay responsive while the model computes, so the engine loop
lives on a background thread and talks to the web side through queues:

    HTTP handler --(command queue)--> engine thread --(per-request queue)--> HTTP handler
                                           |
                                           +--(event bus)--> console WebSockets

Only the engine thread ever touches the engine, so no locks are needed
around the engine's internals.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from dataclasses import dataclass

from ..engine import LLMEngine, SamplingParams
from ..engine.sequence import Sequence


@dataclass
class _Add:
    prompt: str | list[int]
    params: SamplingParams
    request_id: str
    out: asyncio.Queue
    loop: asyncio.AbstractEventLoop
    adapter: str | None = None


@dataclass
class _Abort:
    request_id: str


class EventBus:
    """Fan-out of engine events to any number of async subscribers."""

    def __init__(self):
        self.subscribers: set[tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = set()
        self._last_blocks = 0.0

    def subscribe(self, loop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self.subscribers.add((q, loop))
        return q

    def unsubscribe(self, q) -> None:
        self.subscribers = {(s, l) for s, l in self.subscribers if s is not q}

    def publish(self, ev: dict) -> None:
        if ev.get("type") == "step" and ev.get("blocks") is not None:
            # block snapshots are the heaviest payload: cap at ~30 per second
            now = time.time()
            if now - self._last_blocks < 0.033:
                ev = dict(ev)
                ev["blocks"] = None
            else:
                self._last_blocks = now
        for q, loop in list(self.subscribers):
            loop.call_soon_threadsafe(_put_drop_oldest, q, ev)


def _put_drop_oldest(q: asyncio.Queue, item) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


class EngineRunner:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.cmds: queue.Queue = queue.Queue()
        self.bus = EventBus()
        self.engine.listeners.append(self.bus.publish)
        self.routes: dict[str, tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = {}
        self.step_delay = 0.0  # seconds; >0 = slow motion for the console
        self.paused = False
        self._wake = threading.Event()
        self._stop = False
        self.thread = threading.Thread(target=self._loop, name="forge-engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop = True
        self._wake.set()
        self.thread.join(timeout=5)

    # called from async handlers -------------------------------------------
    def submit(self, prompt, params: SamplingParams, request_id: str, adapter: str | None = None) -> asyncio.Queue:
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()
        self.cmds.put(_Add(prompt, params, request_id, out, loop, adapter))
        self._wake.set()
        return out

    def abort(self, request_id: str) -> None:
        self.cmds.put(_Abort(request_id))
        self._wake.set()

    def run_on_engine(self, fn) -> None:
        """Run `fn(engine)` on the engine thread between steps (config changes)."""
        self.cmds.put(fn)
        self._wake.set()

    # engine thread ---------------------------------------------------------
    def _drain(self) -> None:
        while True:
            try:
                cmd = self.cmds.get_nowait()
            except queue.Empty:
                return
            if isinstance(cmd, _Add):
                seq = self.engine.add_request(cmd.prompt, cmd.params, cmd.request_id, adapter=cmd.adapter)
                self.routes[seq.request_id] = (cmd.out, cmd.loop)
                cmd.loop.call_soon_threadsafe(cmd.out.put_nowait, ("start", seq))
            elif isinstance(cmd, _Abort):
                seq = self.engine.seqs.get(cmd.request_id)
                self.engine.abort(cmd.request_id)
                if seq is not None:
                    self._deliver(seq, "", True)
            else:
                cmd(self.engine)

    def _deliver(self, seq: Sequence, delta: str, finished: bool) -> None:
        route = self.routes.get(seq.request_id)
        if route is None:
            return
        q, loop = route
        loop.call_soon_threadsafe(q.put_nowait, ("delta", seq, delta, finished))
        if finished:
            self.routes.pop(seq.request_id, None)
            self.engine.seqs.pop(seq.request_id, None)

    def _loop(self) -> None:
        while not self._stop:
            self._drain()
            if self.paused or not self.engine.has_work():
                self._wake.wait(timeout=0.25)
                self._wake.clear()
                continue
            try:
                outputs = self.engine.step()
            except Exception as exc:  # keep serving; report to the console
                self.bus.publish({"type": "error", "message": repr(exc), "t": time.time()})
                time.sleep(0.5)
                continue
            for o in outputs:
                self._deliver(o.seq, o.text_delta, o.finished)
            if self.step_delay:
                time.sleep(self.step_delay)
