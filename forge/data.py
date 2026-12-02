"""Turns raw text into training batches.

Tiny Shakespeare is a play script: speeches separated by blank lines, each
starting with "NAME:". We split on blank lines and put an <|eos|> token after
every speech, so the model learns where a speech ends. That gives the engine a
natural stopping point ("finish reason: stop") instead of always running to
max_tokens.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .tokenizer import Tokenizer


def load_speeches(path: str | Path) -> list[str]:
    text = Path(path).read_text()
    return [s.strip() + "\n" for s in text.split("\n\n") if s.strip()]


def encode_corpus(tok: Tokenizer, speeches: list[str]) -> torch.Tensor:
    ids: list[int] = []
    for s in speeches:
        ids.extend(tok.encode(s))
        ids.append(tok.eos_id)
    return torch.tensor(ids, dtype=torch.long)


def split(ids: torch.Tensor, val_frac: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(len(ids) * (1 - val_frac))
    return ids[:n], ids[n:]


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, gen: torch.Generator | None = None):
    """Random windows: x is the input, y is the same window shifted by one.

    The model learns to predict y[t] (the next token) from x[0..t].
    """
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + seq_len] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return x, y
