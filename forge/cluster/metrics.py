"""Rolling request metrics for the gateway: latency, errors, throughput, quality.

Every request that passes through the gateway leaves a RequestRecord. The
autoscaler and the canary gate ask questions like "p95 time-to-first-token of
version v3 over the last 20 seconds" or "online quality of v3's answers since
this rollout stage began".

Online quality reuses the Lab's verse analysis (forge/lab/poetry.py) and the
offline score's weights, minus stop_rate (see online_quality), so offline
evals and live gates judge models on the same terms.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from ..lab.poetry import analyse


@dataclass
class RequestRecord:
    t_start: float
    version: str
    replica: str | None = None
    t_first: float | None = None
    t_end: float | None = None
    ok: bool = False
    status: str = "pending"  # ok | error | no_replica
    finish_reason: str | None = None
    tokens: int = 0
    failovers: int = 0
    text: str = ""
    adapter: str | None = None

    @property
    def ttft(self) -> float | None:
        return (self.t_first - self.t_start) if self.t_first else None

    @property
    def latency(self) -> float | None:
        return (self.t_end - self.t_start) if self.t_end else None


def percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[k]


def online_quality(records: list[RequestRecord]) -> float | None:
    """Quality of live answers, built from the Lab's verse analysis.

    Unlike the offline score, it leaves out stop_rate: live requests carry
    each client's own max_tokens, so "didn't stop" mostly measures the
    client's budget, not the model (a model that writes fuller speeches would
    be punished for it). What remains: variety, meter and rhyme, weighted as
    in forge/lab/evals.quality_score and renormalised to [0, 1].
    """
    done = [r for r in records if r.ok and r.text]
    if len(done) < 3:
        return None
    stats = [analyse(r.text) for r in done]
    lines = sum(s.lines for s in stats) or 1
    rhyme = min(1.0, sum(s.rhyme_rate * s.lines for s in stats) / lines / 0.3)
    rhyme *= min(1.0, (sum(s.sound_variety * s.lines for s in stats) / lines) / 0.6)
    distinct3 = sum(s.distinct3 for s in stats) / len(stats)
    meter = sum(s.meter_rate * s.lines for s in stats) / lines
    return (0.30 * distinct3 + 0.25 * meter + 0.20 * rhyme) / 0.75


@dataclass
class MetricsStore:
    maxlen: int = 6000
    records: deque = field(default_factory=lambda: deque(maxlen=6000))

    def add(self, rec: RequestRecord) -> None:
        self.records.append(rec)

    def select(self, since: float | None = None, seconds: float | None = None, version: str | None = None,
               replica: str | None = None, finished_only: bool = True) -> list[RequestRecord]:
        now = time.time()
        lo = since if since is not None else (now - seconds if seconds else 0)
        out = []
        for r in reversed(self.records):
            if r.t_start < lo:
                break
            if finished_only and r.t_end is None:
                continue
            if version and r.version != version:
                continue
            if replica and r.replica != replica:
                continue
            out.append(r)
        return out

    def stats(self, since: float | None = None, seconds: float | None = 20.0, version: str | None = None,
              replica: str | None = None, with_quality: bool = False) -> dict:
        recs = self.select(since, seconds, version, replica)
        n = len(recs)
        window = (time.time() - since) if since is not None else (seconds or 1)
        ttfts = [r.ttft for r in recs if r.ttft is not None]
        lats = [r.latency for r in recs if r.ok and r.latency is not None]
        errors = sum(r.status in ("error", "no_replica") for r in recs)  # client mistakes (4xx) aren't server errors
        out = {
            "requests": n,
            "rps": round(n / max(window, 1e-6), 2),
            "error_rate": round(errors / n, 4) if n else 0.0,
            "p50_ttft_ms": _ms(percentile(ttfts, 0.5)),
            "p95_ttft_ms": _ms(percentile(ttfts, 0.95)),
            "p95_latency_ms": _ms(percentile(lats, 0.95)),
            "tok_s": round(sum(r.tokens for r in recs) / max(window, 1e-6), 1),
            "failovers": sum(r.failovers for r in recs),
        }
        if with_quality:
            # apples to apples: only base-model answers. LoRA-adapter requests
            # can only run on versions that have the adapters (usually stable),
            # and their very different style would skew the comparison.
            q = online_quality([r for r in recs if not r.adapter])
            out["quality"] = round(q, 4) if q is not None else None
        return out


def _ms(x: float | None) -> float | None:
    return round(x * 1000, 1) if x is not None else None
