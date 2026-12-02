"""Train a Forge model on CPU.

Usage:
  python -m forge.train --preset main  --minutes 25 --out checkpoints/main
  python -m forge.train --preset draft --minutes 8  --out checkpoints/draft

The loop is the standard recipe (docs/03-training.md):
  1. grab a random batch of text windows
  2. forward pass -> predicted next-token scores (logits)
  3. loss = how surprised the model was by the real next tokens
  4. backward pass -> gradients (which way to nudge every weight)
  5. AdamW optimizer step, with warmup + cosine learning-rate schedule
Every `eval_every` steps we measure loss on held-out text (validation) and
save a checkpoint if it improved.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .data import encode_corpus, get_batch, load_speeches, split
from .model import ModelConfig, Transformer
from .tokenizer import Tokenizer
from .weights import save_checkpoint

PRESETS = {
    # ~4.8M parameters: the "target" model the engine serves
    "main": dict(dim=256, n_layers=6, n_heads=8, n_kv_heads=2, ffn_hidden=768),
    # ~0.5M parameters: the fast "draft" model for speculative decoding.
    # Must share the tokenizer with the main model.
    "draft": dict(dim=128, n_layers=2, n_heads=4, n_kv_heads=1, ffn_hidden=384),
    # tiny config for tests
    "test": dict(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=1027)
    ap.add_argument("--preset", default="main", choices=PRESETS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=20.0, help="wall-clock training budget")
    ap.add_argument("--max-steps", type=int, default=100_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast (fast on AMX CPUs)")
    ap.add_argument("--dropout", type=float, default=0.0, help="fights overfitting on small datasets")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # tokenizer: train once, shared by every model
    tok_path = Path(args.tokenizer)
    if tok_path.exists():
        tok = Tokenizer.load(tok_path)
    else:
        print("training tokenizer...")
        tok = Tokenizer.train(Path(args.data).read_text(), args.vocab_size)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(tok_path)
    print(f"vocab size: {tok.vocab_size}")

    ids = encode_corpus(tok, load_speeches(args.data))
    train_ids, val_ids = split(ids)
    print(f"tokens: train={len(train_ids):,} val={len(val_ids):,}")

    cfg = ModelConfig(vocab_size=tok.vocab_size, max_seq_len=512, dropout=args.dropout, **PRESETS[args.preset])
    model = Transformer(cfg)
    print(f"params: {model.num_params():,}  config: {cfg.to_dict()}")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    budget_s = args.minutes * 60
    # Estimate total steps from the time budget after a short timing run,
    # so the cosine schedule actually reaches its end inside the budget.
    total_steps = args.max_steps
    gen = torch.Generator().manual_seed(args.seed)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = min(1.0, (step - args.warmup) / max(1, total_steps - args.warmup))
        min_lr = args.lr * args.min_lr_frac
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        g = torch.Generator().manual_seed(0)
        losses = []
        for _ in range(args.eval_batches):
            x, y = get_batch(val_ids, args.batch_size, args.seq_len, g)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                _, loss = model(x, targets=y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    log = []
    best_val = float("inf")
    t0 = time.time()
    step = 0
    tokens_seen = 0
    model.train()
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_ids, args.batch_size, args.seq_len, gen)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
            _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += x.numel()
        step += 1
        elapsed = time.time() - t0

        if step == 20:
            per_step = elapsed / 20
            total_steps = min(args.max_steps, int(budget_s / per_step))
            print(f"~{per_step * 1000:.0f} ms/step, {x.numel() / per_step:,.0f} tok/s -> planning {total_steps} steps")

        if step % args.eval_every == 0 or step == total_steps:
            val = evaluate()
            entry = dict(step=step, train_loss=round(loss.item(), 4), val_loss=round(val, 4),
                         lr=lr_at(step), tokens=tokens_seen, seconds=round(elapsed, 1))
            log.append(entry)
            print(json.dumps(entry))
            if val < best_val:
                best_val = val
                save_checkpoint(model, tok, out, extra=dict(step=step, val_loss=val, preset=args.preset))
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
        if elapsed > budget_s + 60:
            break

    print(f"done: {step} steps, best val loss {best_val:.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
