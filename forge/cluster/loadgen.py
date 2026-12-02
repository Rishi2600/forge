"""Load generator: realistic traffic patterns for the cluster.

Patterns (requests per second over time):
  steady  constant rate
  spike   base rate with a burst to `peak` for a few seconds every period
  ramp    smooth wave between base and peak, like a day of traffic compressed
  off     nothing

Arrivals are random (Poisson), like real users. Most requests share a long
preamble (so prefix routing has something to work with), and adapter
requests are mixed in when the version has adapters.

Runs inside the gateway (console buttons) or standalone:
  python -m forge.cluster.loadgen --url http://127.0.0.1:9000 --pattern spike --seconds 60
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random
import time
from dataclasses import asdict, dataclass

import httpx

PREAMBLES = [
    "Before we proceed any further, hear me speak. You are all resolved rather to die than to famish?\n",
    "Now is the winter of our discontent made glorious summer by this sun of York.\n",
    "O, that this too too solid flesh would melt, thaw and resolve itself into a dew.\n",
]
SPEAKERS = ["ROMEO", "JULIET", "MENENIUS", "KING RICHARD III", "ISABELLA", "LEONTES", "DUKE VINCENTIO",
            "QUEEN MARGARET", "CORIOLANUS", "LUCIO", "PETRUCHIO", "PROSPERO"]


@dataclass
class LoadPattern:
    name: str = "off"
    base_rps: float = 4.0
    peak_rps: float = 30.0
    period_s: float = 40.0
    spike_s: float = 10.0
    adapters: tuple = ()

    def rate(self, t: float) -> float:
        if self.name == "off":
            return 0.0
        if self.name == "steady":
            return self.base_rps
        if self.name == "spike":
            return self.peak_rps if (t % self.period_s) < self.spike_s else self.base_rps
        if self.name == "ramp":
            return self.base_rps + (self.peak_rps - self.base_rps) * 0.5 * (1 - math.cos(2 * math.pi * t / self.period_s))
        raise ValueError(self.name)


def make_request(rng: random.Random, adapters=()) -> dict:
    speaker = rng.choice(SPEAKERS)
    prompt = (rng.choice(PREAMBLES) + "<|eos|>" if rng.random() < 0.7 else "") + f"{speaker}:\n"
    body = {"prompt": prompt, "max_tokens": rng.randint(24, 80), "temperature": 0.8, "top_p": 0.95,
            "stream": rng.random() < 0.5}
    if adapters and rng.random() < 0.15:
        body["model"] = f"forge-shakespeare:{rng.choice(list(adapters))}"
    return body


class LoadGenerator:
    def __init__(self, url: str, seed: int | None = None):
        self.url = url.rstrip("/")
        self.pattern = LoadPattern()
        self.rng = random.Random(seed)
        self.sent = 0
        self.ok = 0
        self.failed = 0
        self.t0 = time.time()
        self._task: asyncio.Task | None = None
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0))

    def set(self, pattern: LoadPattern) -> None:
        self.pattern = pattern
        self.t0 = time.time()
        if pattern.name != "off" and (self._task is None or self._task.done()):
            self._task = asyncio.get_event_loop().create_task(self._run())

    async def _one(self, body: dict) -> None:
        try:
            if body["stream"]:
                async with self._client.stream("POST", self.url + "/v1/completions", json=body) as r:
                    async for _ in r.aiter_lines():
                        pass
                    good = r.status_code == 200
            else:
                r = await self._client.post(self.url + "/v1/completions", json=body)
                good = r.status_code == 200
        except Exception:
            good = False
        self.ok += good
        self.failed += not good

    async def _run(self) -> None:
        while self.pattern.name != "off":
            rate = self.pattern.rate(time.time() - self.t0)
            if rate <= 0:
                await asyncio.sleep(0.2)
                continue
            await asyncio.sleep(self.rng.expovariate(rate))  # Poisson arrivals
            self.sent += 1
            asyncio.get_event_loop().create_task(self._one(make_request(self.rng, self.pattern.adapters)))

    def status(self) -> dict:
        return {**asdict(self.pattern), "current_rps": round(self.pattern.rate(time.time() - self.t0), 2),
                "sent": self.sent, "ok": self.ok, "failed": self.failed}

    async def close(self) -> None:
        self.pattern = LoadPattern()
        await self._client.aclose()


async def _cli(args) -> None:
    gen = LoadGenerator(args.url, seed=args.seed)
    gen.set(LoadPattern(args.pattern, args.base_rps, args.peak_rps, args.period))
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        await asyncio.sleep(2)
        print(gen.status(), flush=True)
    await gen.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9000")
    ap.add_argument("--pattern", default="spike", choices=["steady", "spike", "ramp"])
    ap.add_argument("--base-rps", type=float, default=4.0)
    ap.add_argument("--peak-rps", type=float, default=30.0)
    ap.add_argument("--period", type=float, default=40.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=None)
    asyncio.run(_cli(ap.parse_args()))


if __name__ == "__main__":
    main()
