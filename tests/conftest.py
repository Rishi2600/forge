import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.model import ModelConfig, Transformer  # noqa: E402

torch.set_num_threads(2)


class FakeTokenizer:
    """Minimal tokenizer stand-in: token ids are their own text."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.eos_id = vocab_size - 1

    def encode(self, text):
        return [int(t) for t in text.split()]

    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)

    def token_str(self, i):
        return f"<{i}>"


def make_model(vocab=64, dim=32, layers=2, heads=4, kv_heads=2, ffn=64, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=vocab, dim=dim, n_layers=layers, n_heads=heads,
                      n_kv_heads=kv_heads, ffn_hidden=ffn, max_seq_len=256)
    m = Transformer(cfg)
    # larger init so greedy outputs are not dominated by ties
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.mul_(4.0)
    return m.to(dtype).eval()


@pytest.fixture
def model():
    return make_model()


@pytest.fixture
def tok():
    return FakeTokenizer(64)
