# Forge shortcuts. Run from the repo root.
# Everything runs inside the project virtual environment in .venv/
# (create it once with: make setup). `make help` lists the targets.

VENV ?= .venv
PY   := $(VENV)/bin/python
PIP  := $(VENV)/bin/pip
# CPU-only torch on Linux/Windows (small download). macOS wheels on the
# normal index are already CPU/Apple builds, so use that there.
TORCH_INDEX ?= $(if $(filter Darwin,$(shell uname -s)),https://pypi.org/simple,https://download.pytorch.org/whl/cpu)

.PHONY: help setup setup-gpu check serve cluster demo-traffic reset-cluster test test-fast bench shots \
        train train-main train-draft lab eval adapters grpo merge broken clean-venv clean-logs

help:             ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

# ----------------------------------------------------------------- setup
setup:            ## create .venv, install CPU-only torch + all dependencies
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install torch --index-url $(TORCH_INDEX)
	$(PIP) install -r requirements-dev.txt

setup-gpu:        ## same, but with the default (CUDA) torch build
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt

check:            ## verify the install: imports, checkpoints, one generation
	$(PY) scripts/check_install.py

# ----------------------------------------------------------------- run
serve:            ## one engine + live console at http://127.0.0.1:8000
	$(PY) -m forge.server --model checkpoints/main --draft checkpoints/draft --adapters-dir checkpoints/adapters

cluster:          ## gateway + replicas + cluster console at http://127.0.0.1:9000
	$(PY) -m forge.cluster --min 1 --max 4

demo-traffic:     ## send 90 s of spike traffic to a running cluster
	$(PY) -m forge.cluster.loadgen --url http://127.0.0.1:9000 --pattern spike --seconds 90

reset-cluster:    ## restore the default model registry (stable = v2) after promotions
	rm -f cluster/registry.json

# ----------------------------------------------------------------- tests
test:             ## full test suite, 70 tests (~30 s, includes real cluster processes)
	$(PY) -m pytest -q

test-fast:        ## everything except the multi-process cluster test (~15 s)
	$(PY) -m pytest -q --ignore=tests/test_cluster_integration.py

bench:            ## engine benchmarks -> bench/results.md
	$(PY) bench/bench.py --model checkpoints/main --draft checkpoints/draft

shots:            ## screenshot a running engine console (needs playwright)
	$(PY) scripts/screenshot_console.py --out shots --slowmo 60

# ----------------------------------------------------------------- training
train: train-main train-draft   ## retrain both base models (~25 min on 2 cores)

train-main:       ## main model, 4.8M params, with dropout
	$(PY) -m forge.train --preset main --minutes 60 --max-steps 1300 --bf16 --dropout 0.2 --out checkpoints/main

train-draft:      ## draft model for speculative decoding, 0.5M params
	$(PY) -m forge.train --preset draft --minutes 6 --bf16 --out checkpoints/draft

# ----------------------------------------------------------------- lab
adapters:         ## train the 3 LoRA adapters (tempest, shrew, villain)
	for a in tempest shrew villain; do $(PY) -m forge.lab.sft --name $$a --steps 150; done

grpo:             ## RL: teach the model to rhyme (~25 min on 2 cores)
	$(PY) -m forge.lab.grpo --steps 250 --out checkpoints/adapters/rhymer

merge:            ## fold the rhymer adapter into a full model version
	$(PY) -m forge.lab.merge --adapter checkpoints/adapters/rhymer --out checkpoints/main_rhymer

broken:           ## make the deliberately corrupted version used in rollback demos
	$(PY) -m forge.lab.corrupt --out checkpoints/main_broken

eval:             ## evaluate the base model -> lab/leaderboard.md
	$(PY) -m forge.lab.evals --model checkpoints/main --name base

lab:              ## full Lab pipeline: GRPO, evals for everything, merge (~30 min)
	PY=$(PY) sh scripts/lab_pipeline.sh

# ----------------------------------------------------------------- cleanup
clean-venv:       ## delete the virtual environment
	rm -rf $(VENV)

clean-logs:       ## delete logs and screenshots
	rm -rf logs shots
