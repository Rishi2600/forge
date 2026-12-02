"""Model registry: the versions the cluster knows how to deploy.

A version is a recipe for starting a replica: which checkpoint, optional
draft model and adapters, and (for testing) injected faults. `lab_name` links
a version to its row in lab/leaderboard.json, which the canary controller
uses as an offline gate before any live traffic reaches it.

The registry lives in cluster/registry.json; DEFAULT_REGISTRY is written
there on first start.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_REGISTRY = {
    "stable": "v2",
    "versions": {
        "v1": {
            "checkpoint": "checkpoints/main_v1",
            "lab_name": "main_v1_no_dropout",
            "description": "first model (no dropout, overfit earlier)",
        },
        "v2": {
            "checkpoint": "checkpoints/main",
            "draft": "checkpoints/draft",
            "adapters_dir": "checkpoints/adapters",
            "lab_name": "base",
            "description": "dropout retrain + LoRA adapters + speculative decoding",
        },
        "v3-rhymer": {
            "checkpoint": "checkpoints/main_rhymer",
            "draft": "checkpoints/draft",
            "lab_name": "main_rhymer",
            "description": "GRPO rhyme-tuned (adapter merged into the weights)",
        },
        "v3-slow": {
            "checkpoint": "checkpoints/main_rhymer",
            "lab_name": "main_rhymer",
            "faults": {"latency_ms": 600},
            "description": "rollback demo: good model, but every request is 600 ms slower",
        },
        "v3-broken": {
            "checkpoint": "checkpoints/main_broken",
            "lab_name": "main_broken",
            "description": "rollback demo: weights corrupted with noise (writes gibberish)",
        },
    },
}


class Registry:
    def __init__(self, path: str | Path = "cluster/registry.json"):
        self.path = Path(path)
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(DEFAULT_REGISTRY, indent=2))
        self.data = json.loads(self.path.read_text())

    @property
    def versions(self) -> dict:
        return self.data["versions"]

    @property
    def stable(self) -> str:
        return self.data["stable"]

    def set_stable(self, version: str) -> None:
        self.data["stable"] = version
        self.path.write_text(json.dumps(self.data, indent=2))

    def get(self, version: str) -> dict:
        if version not in self.versions:
            raise KeyError(f"unknown version {version!r}; known: {sorted(self.versions)}")
        return self.versions[version]

    def available(self, version: str) -> bool:
        return Path(self.get(version)["checkpoint"], "config.json").exists()

    def offline_row(self, version: str, leaderboard: str | Path = "lab/leaderboard.json") -> dict | None:
        name = self.get(version).get("lab_name")
        p = Path(leaderboard)
        if not name or not p.exists():
            return None
        for row in json.loads(p.read_text()):
            if row["name"] == name:
                return row
        return None

    def offline_quality(self, version: str, leaderboard: str | Path = "lab/leaderboard.json") -> float | None:
        row = self.offline_row(version, leaderboard)
        return row.get("quality") if row else None

    def offline_ppl(self, version: str, leaderboard: str | Path = "lab/leaderboard.json") -> float | None:
        row = self.offline_row(version, leaderboard)
        return row.get("val_ppl") if row else None
