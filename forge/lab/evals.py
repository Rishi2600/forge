"""The eval suite: an automatic report card for any model version.

  python -m forge.lab.evals --model checkpoints/main --name base
  python -m forge.lab.evals --model checkpoints/main --adapter checkpoints/adapters/villain --name villain

Every run generates text for a fixed set of prompts (fixed seeds, so runs are
comparable), scores it, and adds a row to lab/leaderboard.json + .md.

Metrics
  val_ppl        perplexity on held-out Shakespeare (lower = better language model)
  voice_ppl      perplexity on held-out speeches of the adapter's characters
                 (only for adapters; lower = the style was learned)
  rhyme_rate     share of generated lines that rhyme with one of the 2 lines before
  meter_rate     share of lines with 8..12 syllables (iambic pentameter has 10)
  distinct3      1.0 = no repeated word-trigrams; low = stuck in loops
  sound_variety  unique line-ending sounds / lines; low = every line rhymes on the
                 same sound (be / see / thee): technically rhyming, artistically collapsed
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
    # rhyming on one sound over and over (be / see / thee) only earns partial credit
    rhyme *= min(1.0, m.get("sound_variety", 1.0) / 0.6)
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
        "sound_variety": round(wavg("sound_variety"), 4),
        "stop_rate": round(sum(r == "stop" for _, _, r in samples) / len(samples), 4),
        "avg_lines": round(total_lines / len(samples), 2),
    }


def run_eval(model, tok, name: str, data_path: str = "data/tinyshakespeare.txt", adapter_dir: str | None = None,
             cfg: EvalConfig | None = None, voice_speakers: list[str] | None = None) -> dict:
    cfg = cfg or EvalConfig()
    t0 = time.time()
    engine = LLMEngine(model, tok, EngineConfig(num_blocks=1024, max_num_seqs=64, max_batched_tokens=1024))
    adapter = None
    if adapter_dir:
        adapter = engine.load_adapter(adapter_dir)
        voice_speakers = voice_speakers or engine.adapters[adapter].config.get("speakers")
    prompts = eval_prompts(data_path, cfg.n_prompts, cfg.seed)
    if voice_speakers:  # adapters are judged on their own characters' prompts
        prompts = [f"{voice_speakers[i % len(voice_speakers)]}:\n" for i in range(cfg.n_prompts)]
    samples = generate_samples(engine, prompts, cfg, adapter)
    metrics = score_samples(samples)

    speeches = load_speeches(data_path)
    _, val = split(encode_corpus(tok, speeches))
    from .lora import use_adapter  # local import: lora imports nothing from evals

    with use_adapter(model, adapter):
        # SFT voice adapters train on speeches from the held-out tail, so val_ppl
        # would be contaminated for them (they report voice_ppl instead). RL
        # adapters never see that text, so their val_ppl is a fair drift check.
        contaminated = bool(adapter and voice_speakers)
        metrics["val_ppl"] = None if contaminated else round(perplexity(model, val, max_windows=cfg.ppl_windows), 3)
        if voice_speakers:
            from .sft import speaker_split

            _, held = speaker_split(speeches, voice_speakers)
            metrics["voice_ppl"] = round(perplexity(model, encode_corpus(tok, held), max_windows=cfg.ppl_windows), 3)
    metrics["quality"] = quality_score(metrics)
    report = {"name": name, "adapter": adapter, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "seconds": round(time.time() - t0, 1), "config": asdict(cfg), "metrics": metrics,
              "samples": [{"prompt": p, "text": t, "finish": r} for p, t, r in samples[:6]]}
    return report


def save_report(report: dict, lab_dir: Path = LAB_DIR) -> None:
    lab_dir.mkdir(parents=True, exist_ok=True)
    (lab_dir / "reports").mkdir(exist_ok=True)
    (lab_dir / "reports" / f"{report['name']}.json").write_text(json.dumps(report, indent=2))
    board_path = lab_dir / "leaderboard.json"
    board = json.loads(board_path.read_text()) if board_path.exists() else []
    board = [r for r in board if r["name"] != report["name"]]
    board.append({"name": report["name"], "adapter": report["adapter"], "time": report["time"], **report["metrics"]})
    board.sort(key=lambda r: -r["quality"])
    board_path.write_text(json.dumps(board, indent=2))
    (lab_dir / "leaderboard.md").write_text(leaderboard_md(board))


def leaderboard_md(board: list[dict]) -> str:
    cols = ["name", "quality", "rhyme_rate", "sound_variety", "meter_rate", "distinct3", "stop_rate", "val_ppl", "voice_ppl"]
    lines = ["# Forge Lab leaderboard", "", "Sorted by `quality`. See docs/11-evals.md for what each column means.",
             "The cluster deploys a version only if its quality is within 0.10 of stable's and its `val_ppl`",
             "is at most 1.5x stable's: high quality with high perplexity (rhymer_v1, rhymer_v2) means the",
             "model games the form metrics while its language degrades (docs 14 and 17).", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in board:
        lines.append("| " + " | ".join("-" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--n-prompts", type=int, default=48)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    from ..weights import load_checkpoint

    model, tok = load_checkpoint(args.model)
    report = run_eval(model, tok, args.name, args.data, args.adapter, EvalConfig(n_prompts=args.n_prompts))
    save_report(report)
    print(json.dumps(report["metrics"], indent=2))
    print(f"\nsample ({report['samples'][0]['prompt'].strip()}):\n{report['samples'][0]['text']}")


if __name__ == "__main__":
    main()
