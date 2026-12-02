#!/bin/sh
# The whole Forge Lab pipeline, after the base models and LoRA adapters exist:
# GRPO rhyme training -> merge -> evals for every version and adapter.
set -e
PY=${PY:-.venv/bin/python}
$PY -u -m forge.lab.grpo --steps ${GRPO_STEPS:-250} --out checkpoints/adapters/rhymer
$PY -m forge.lab.merge --adapter checkpoints/adapters/rhymer --out checkpoints/main_rhymer
[ -d checkpoints/main_broken ] || $PY -m forge.lab.corrupt --out checkpoints/main_broken
$PY -m forge.lab.evals --model checkpoints/main --name base
for a in tempest shrew villain rhymer rhymer_v1 rhymer_v2; do
  [ -d checkpoints/adapters/$a ] && $PY -m forge.lab.evals --model checkpoints/main --adapter checkpoints/adapters/$a --name $a
done
$PY -m forge.lab.evals --model checkpoints/main_rhymer --name main_rhymer
$PY -m forge.lab.evals --model checkpoints/main_v1 --name main_v1_no_dropout
$PY -m forge.lab.evals --model checkpoints/main_broken --name main_broken
echo LAB_PIPELINE_DONE
