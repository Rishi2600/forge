"""Start Forge Cluster.

  python -m forge.cluster                       # gateway on :9000, console at /
  python -m forge.cluster --max 6 --threads-per-replica 2   # on a bigger machine

Point OpenAI clients at http://127.0.0.1:9000/v1 exactly as with a single server.
"""

from __future__ import annotations

import argparse

import uvicorn

from .autoscaler import ScalePolicy
from .gateway import ClusterConfig, create_cluster_app
from .rollout import GateRules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--registry", default="cluster/registry.json")
    ap.add_argument("--base-port", type=int, default=8100, help="replicas get ports from here up")
    ap.add_argument("--threads-per-replica", type=int, default=1)
    ap.add_argument("--num-blocks", type=int, default=160, help="KV-cache blocks per replica")
    ap.add_argument("--routing", default="prefix", choices=["prefix", "least_loaded", "round_robin"])
    ap.add_argument("--min", type=int, default=1, help="minimum replicas")
    ap.add_argument("--max", type=int, default=4, help="maximum replicas")
    ap.add_argument("--target-load", type=float, default=3.0, help="in-flight + queued requests per replica")
    ap.add_argument("--no-autoscale", action="store_true")
    ap.add_argument("--stage-seconds", type=float, default=20.0, help="minimum length of each canary stage")
    args = ap.parse_args()
    cfg = ClusterConfig(port=args.port, registry=args.registry, base_port=args.base_port,
                        threads_per_replica=args.threads_per_replica, num_blocks=args.num_blocks,
                        routing=args.routing, autoscale=not args.no_autoscale,
                        policy=ScalePolicy(min_replicas=args.min, max_replicas=args.max, target_load=args.target_load),
                        rules=GateRules(stage_s=args.stage_seconds))
    app = create_cluster_app(cfg)
    print(f"Forge Cluster gateway on http://{args.host}:{args.port}  (console at /, API at /v1)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
