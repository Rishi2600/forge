"""The eval suite: an automatic report card for any model version.

Every run generates text for a fixed set of prompts (fixed seeds, so runs are
comparable) and scores it.

Metrics
  val_ppl        perplexity on held-out Shakespeare (lower = better language model)
  voice_ppl      perplexity on held-out speeches of the adapter's characters
                 (only for adapters; lower = the style was learned)
  rhyme_rate     share of generated lines that rhyme with one of the 2 lines before
  meter_rate     share of lines with 8..12 syllables (iambic pentameter has 10)
  distinct3      1.0 = no repeated word-trigrams; low = stuck in loops
  stop_rate      share of samples that ended by themselves (<|eos|>)
  quality        one combined score in [0, 1] used by the cluster's canary gate

See docs/11-evals.md.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ..data import encode_corpus, load_speeches, split
from ..engine import EngineConfig, LLMEngine, SamplingParams
from .poetry import analyse

LAB_DIR = Path("lab")


@dataclass
class EvalConfig:
    n_prompts: int = 48
    max_tokens: int = 96
    temperature: float = 0.8
    top_p: float = 0.95
    seed: int = 1234
    ppl_windows: int = 40


def quality_score(m: dict) -> float:
    """One number for 'is this version good?', used to gate canary rollouts.

    Weights: fluency (distinct3, stop_rate, meter) matters most; rhyme is a
    bonus. A model that loops, never stops, or writes broken lines scores low
    even if it rhymes.
    """
    rhyme = min(1.0, m["rhyme_rate"] / 0.3)  # 30% rhymed lines counts as full marks
    return round(0.30 * m["distinct3"] + 0.25 * m["stop_rate"] + 0.25 * m["meter_rate"] + 0.20 * rhyme, 4)


def eval_prompts(data_path: str, n: int, seed: int) -> list[str]:
    """Speaker headers from the held-out tail of the corpus, e.g. 'ROMEO:\\n'."""
    speeches = load_speeches(data_path)
    tail = speeches[int(len(speeches) * 0.9):]
    rng = random.Random(seed)
    heads = [s.split("\n", 1)[0] + "\n" for s in tail if s.split("\n", 1)[0].endswith(":")]
    return [heads[i % len(heads)] for i in rng.sample(range(len(heads)), min(n, len(heads)))]


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, seq_len: int = 256, max_windows: int = 40) -> float:
    was_training = model.training
    model.eval()
    losses = []
    stop = min(len(ids) - seq_len - 1, max_windows * seq_len)
    for start in range(0, max(stop, 1), seq_len):
        x = ids[start:start + seq_len].unsqueeze(0)
        y = ids[start + 1:start + 1 + seq_len].unsqueeze(0)
        if y.numel() < x.numel():
            break
        _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train(was_training)
    return float(math.exp(sum(losses) / len(losses))) if losses else float("nan")


def generate_samples(engine: LLMEngine, prompts: list[str], cfg: EvalConfig, adapter: str | None = None):
    params = [SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature, top_p=cfg.top_p,
                             seed=cfg.seed + i) for i in range(len(prompts))]
    seqs = [engine.add_request(p, sp, adapter=adapter) for p, sp in zip(prompts, params)]
    while engine.has_work():
        engine.step()
    return [(p, engine.output_text(s), s.finish_reason) for p, s in zip(prompts, seqs)]


def score_samples(samples) -> dict:
    texts = [t for _, t, _ in samples]
    stats = [analyse(t) for t in texts]
    total_lines = sum(s.lines for s in stats) or 1

    def wavg(attr):  # weight each sample by its number of lines
        return sum(getattr(s, attr) * s.lines for s in stats) / total_lines

    return {
        "rhyme_rate": round(wavg("rhyme_rate"), 4),
        "meter_rate": round(wavg("meter_rate"), 4),
        "syllable_dev": round(wavg("syllable_dev"), 3),
        "distinct3": round(sum(s.distinct3 for s in stats) / len(stats), 4),
        "repeated_lines": round(wavg("repeated_lines"), 4),
        "stop_rate": round(sum(r == "stop" for _, _, r in samples) / len(samples), 4),
        "avg_lines": round(total_lines / len(samples), 2),
    }
