"""Byte-level BPE tokenizer, written from scratch.

How it works, in one paragraph:
Start with the 256 possible byte values as the base vocabulary, so any text
can always be encoded. Then repeatedly find the most frequent pair of adjacent
tokens in the training text and merge it into a new token. After N merges the
vocabulary has 256 + N tokens, and common chunks like " the" or "ing" become a
single token. Encoding replays the merges in the order they were learned.

See docs/01-tokenizer.md for the beginner walkthrough.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

# Split text into word-like chunks before BPE so merges never cross word
# boundaries (a space stays attached to the start of the next word).
PRETOKENIZE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>"]


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = merges or []
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        # rank[pair] = order in which the merge was learned (lower = earlier)
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special = {tok: base + i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.special_inv = {v: k for k, v in self.special.items()}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(SPECIAL_TOKENS)

    @property
    def bos_id(self) -> int:
        return self.special["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special["<|pad|>"]

    # --------------------------------------------------------------- training
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> "Tokenizer":
        """Learn (vocab_size - 256 - specials) merges from `text`.

        Uses incremental pair counting: instead of recounting every pair after
        each merge, only the words that contained the merged pair are updated.
        This keeps training fast in pure Python.
        """
        n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        assert n_merges > 0, "vocab_size must be larger than 256 + specials"

        # Count unique chunks; BPE runs on unique chunks weighted by frequency.
        chunk_freq: dict[bytes, int] = defaultdict(int)
        for chunk in PRETOKENIZE.findall(text):
            chunk_freq[chunk.encode("utf-8")] += 1
        words: list[list[int]] = [list(c) for c in chunk_freq]
        freqs: list[int] = list(chunk_freq.values())

        pair_count: dict[tuple[int, int], int] = defaultdict(int)
        pair_where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for a, b in zip(w, w[1:]):
                pair_count[(a, b)] += freqs[wi]
                pair_where[(a, b)].add(wi)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_count:
                break
            best = max(pair_count, key=pair_count.get)
            if pair_count[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for wi in list(pair_where[best]):
                w = words[wi]
                f = freqs[wi]
                # remove this word's old pair contributions
                for a, b in zip(w, w[1:]):
                    pair_count[(a, b)] -= f
                    if pair_count[(a, b)] <= 0:
                        del pair_count[(a, b)]
                    pair_where[(a, b)].discard(wi)
                w = _merge(w, best, new_id)
                words[wi] = w
                for a, b in zip(w, w[1:]):
                    pair_count[(a, b)] += f
                    pair_where[(a, b)].add(wi)
            pair_where.pop(best, None)
            if verbose and (step % 100 == 0 or step == n_merges - 1):
                tok = cls(merges).vocab[new_id]
                print(f"merge {step + 1}/{n_merges}: {tok!r}")
        return cls(merges)

    # --------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # pick the adjacent pair that was learned earliest
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, 1 << 30))
            if pair not in self.rank:
                break
            ids = _merge(ids, pair, 256 + self.rank[pair])
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        """Encode text. Special token strings inside `text` are recognised."""
        out: list[int] = [self.bos_id] if bos else []
        pattern = "(" + "|".join(re.escape(s) for s in SPECIAL_TOKENS) + ")"
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in self.special:
                out.append(self.special[part])
                continue
            for chunk in PRETOKENIZE.findall(part):
                out.extend(self._encode_chunk(chunk))
        if eos:
            out.append(self.eos_id)
        return out

    def decode_bytes(self, ids: list[int]) -> bytes:
        return b"".join(self.vocab.get(i, b"") for i in ids if i not in self.special_inv)

    def decode(self, ids: list[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        """Human-readable form of a single token (used by the console)."""
        if i in self.special_inv:
            return self.special_inv[i]
        return self.vocab.get(i, b"").decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"type": "forge-bpe", "merges": self.merges}))

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        data = json.loads(Path(path).read_text())
        return cls([tuple(m) for m in data["merges"]])


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    a, b = pair
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
