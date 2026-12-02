#!/bin/sh
# Build forge.tar for handoff: source, checkpoints, docs, lab results, consoles.
# Excludes the venv, caches, logs and screenshots. Run from the repo root.
set -e
cd "$(dirname "$0")/.."
NAME=$(basename "$PWD")
rm -f cluster/registry.json          # regenerated from DEFAULT_REGISTRY on first start
find . -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf .pytest_cache
cd ..
tar --exclude="$NAME/.venv" --exclude="$NAME/logs" --exclude="$NAME/shots" \
    --exclude="*.pyc" -cf forge.tar "$NAME"
ls -la forge.tar
