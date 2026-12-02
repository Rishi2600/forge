"""Supervised fine-tuning (SFT) of a LoRA adapter on one group of characters.

  python -m forge.lab.sft --name villain --speakers "GLOUCESTER,KING RICHARD III"

The base model stays frozen; only the adapter's A/B matrices learn. Training
text is every speech by the chosen speakers. 10% of their speeches are held
out, and the checkpoint with the best held-out perplexity ("voice_ppl") is
kept, which stops the adapter from just memorising the training speeches.

See docs/12-lora.md.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from ..data import encode_corpus, get_batch, load_speeches
from ..weights import load_checkpoint
from .evals import perplexity
from .lora import DEFAULT_TARGETS, add_adapter, save_adapter, use_adapter

# The base model trained on the first 90% of the corpus. The last 10% is
# mostly The Tempest (never seen) and The Taming of the Shrew (mostly unseen),
# so those adapters teach genuinely new voices. "villain" uses characters the
# base model already knows well: a control showing that adapting to familiar
# text gains little.
ADAPTER_PRESETS = {
    "tempest": ["PROSPERO", "MIRANDA", "ARIEL", "CALIBAN", "GONZALO", "SEBASTIAN", "ANTONIO", "ALONSO",
                "FERDINAND", "STEPHANO", "TRINCULO"],
    "shrew": ["PETRUCHIO", "KATHARINA"],
    "villain": ["GLOUCESTER", "KING RICHARD III"],
}


def speaker_split(speeches: list[str], speakers: list[str], held_frac: float = 0.15, seed: int = 0):
    """(train, held_out) speeches whose header is one of `speakers`."""
    names = {s.rstrip(":") for s in speakers}
    mine = [s for s in speeches if s.split("\n", 1)[0].rstrip(":") in names]
    rng = random.Random(seed)
    idx = list(range(len(mine)))
    rng.shuffle(idx)
    n_held = max(1, int(len(mine) * held_frac))
    held = {i for i in idx[:n_held]}
    return [mine[i] for i in range(len(mine)) if i not in held], [mine[i] for i in sorted(held)]


def train_adapter(model, tok, name: str, speakers: list[str], data_path: str, out_dir: str,
                  rank: int = 8, alpha: float = 16.0, steps: int = 400, lr: float = 1e-3,
                  batch_size: int = 16, seq_len: int = 128, eval_every: int = 25, dropout: float = 0.05,
                  base_name: str = "checkpoints/main", seed: int = 0, log=print) -> dict:
    torch.manual_seed(seed)
    speeches = load_speeches(data_path)
    train_s, held_s = speaker_split(speeches, speakers)
    train_ids = encode_corpus(tok, train_s)
    held_ids = encode_corpus(tok, held_s)
    log(f"[{name}] speakers={speakers} train speeches={len(train_s)} ({len(train_ids):,} tokens), "
        f"held-out={len(held_s)} ({len(held_ids):,} tokens)")

    for p in model.parameters():
        p.requires_grad_(False)
    params = add_adapter(model, name, rank, alpha, DEFAULT_TARGETS, trainable=True, dropout=dropout)
    n_params = sum(p.numel() for p in params)
    log(f"[{name}] trainable LoRA params: {n_params:,} ({100 * n_params / model.num_params():.1f}% of the model)")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)

    def held_ppl():
        with use_adapter(model, name):
            return perplexity(model, held_ids, seq_len=min(seq_len, len(held_ids) - 2), max_windows=20)

    with use_adapter(model, None):
        base_ppl = perplexity(model, held_ids, seq_len=min(seq_len, len(held_ids) - 2), max_windows=20)
    best, history, t0 = float("inf"), [], time.time()
    config = {"rank": rank, "alpha": alpha, "targets": list(DEFAULT_TARGETS), "speakers": speakers,
              "base_model": base_name, "base_voice_ppl": round(base_ppl, 3), "params": n_params}
    model.train()
    with use_adapter(model, name):
        for step in range(1, steps + 1):
            for g in opt.param_groups:  # cosine decay
                g["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.tensor(step / steps * 3.14159)).item()))
            x, y = get_batch(train_ids, batch_size, seq_len, gen)
            _, loss = model(x, targets=y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % eval_every == 0 or step == steps:
                ppl = held_ppl()
                history.append({"step": step, "train_loss": round(loss.item(), 4), "voice_ppl": round(ppl, 3)})
                log(f"[{name}] step {step} train_loss {loss.item():.3f} voice_ppl {ppl:.2f} (base {base_ppl:.2f})")
                if ppl < best:
                    best = ppl
                    save_adapter(model, name, out_dir, {**config, "best_step": step, "voice_ppl": round(ppl, 3)})
    model.eval()
    (Path(out_dir) / "train_log.json").write_text(json.dumps(history, indent=1))
    log(f"[{name}] done in {time.time() - t0:.0f}s: voice ppl {base_ppl:.2f} -> {best:.2f}")
    return {"name": name, "base_voice_ppl": base_ppl, "voice_ppl": best, "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/main")
    ap.add_argument("--name", required=True, help=f"adapter name; presets: {', '.join(ADAPTER_PRESETS)}")
    ap.add_argument("--speakers", default=None, help="comma-separated speaker names (default: preset)")
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--out", default=None, help="default: checkpoints/adapters/<name>")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    speakers = args.speakers.split(",") if args.speakers else ADAPTER_PRESETS.get(args.name)
    if not speakers:
        raise SystemExit(f"unknown preset {args.name!r}; pass --speakers")
    model, tok = load_checkpoint(args.model)
    train_adapter(model, tok, args.name, speakers, args.data, args.out or f"checkpoints/adapters/{args.name}",
                  rank=args.rank, alpha=args.alpha, steps=args.steps, lr=args.lr, base_name=args.model)


if __name__ == "__main__":
    main()
