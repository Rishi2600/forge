"""Verse analysis: rhyme, meter, repetition.

Shared by three parts of Forge:
  - the eval suite (forge/lab/evals.py) to score model versions
  - the GRPO reward (forge/lab/grpo.py) to teach the model to rhyme
  - the cluster's canary gate (forge/cluster) to judge live traffic

Pronunciations come from the CMU Pronouncing Dictionary via the
`pronouncing` package when it is installed. Shakespearean words it doesn't
know ("deliver'd", "thou'rt") fall back to spelling-based rules.

See docs/11-evals.md.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache

try:
    import pronouncing  # CMU dictionary, ~134k English words

    _HAVE_CMU = True
except ImportError:  # pragma: no cover - exercised only without the package
    pronouncing = None
    _HAVE_CMU = False

SPEAKER = re.compile(r"^[A-Z][A-Za-z .'\-]{1,30}:$")
WORD = re.compile(r"[A-Za-z']+")
VOWELS = "aeiouy"


def normalise(word: str) -> str:
    w = word.lower().strip("'")
    if w.endswith("'d"):  # deliver'd -> delivered
        w = w[:-2] + "ed"
    return w.replace("'", "")


@lru_cache(maxsize=50_000)
def _phones(word: str) -> str | None:
    if not _HAVE_CMU:
        return None
    ph = pronouncing.phones_for_word(word)
    return ph[0] if ph else None


@lru_cache(maxsize=50_000)
def rhyme_key(word: str) -> str | None:
    """The sound from the last stressed vowel to the end ("night" -> "AY1 T")."""
    w = normalise(word)
    if len(w) < 2:
        return None
    ph = _phones(w)
    if ph:
        return pronouncing.rhyming_part(ph)
    # spelling fallback: last vowel group + everything after it ("night" -> "ight")
    m = re.search(r"[aeiouy]+[^aeiouy]*$", w)
    if not m:
        return None
    return "~" + (w[m.start() - 1:] if m.start() > 0 and len(m.group()) < 3 else m.group())


def rhymes(a: str, b: str) -> bool:
    """True if two different words rhyme. Identical words never count."""
    na, nb = normalise(a), normalise(b)
    if not na or not nb or na == nb:
        return False
    ka, kb = rhyme_key(na), rhyme_key(nb)
    return ka is not None and ka == kb


@lru_cache(maxsize=50_000)
def syllables(word: str) -> int:
    w = normalise(word)
    if not w:
        return 0
    ph = _phones(w)
    if ph:
        return pronouncing.syllable_count(ph)
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1  # silent e
    return max(1, n)


def verse_lines(text: str) -> list[str]:
    """Non-empty lines that are verse (speaker headers like 'ROMEO:' removed)."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if s and not SPEAKER.match(s) and WORD.search(s):
            out.append(s)
    return out


def last_word(line: str) -> str:
    words = WORD.findall(line)
    return words[-1] if words else ""


@dataclass
class VerseStats:
    lines: int
    rhyme_rate: float  # share of lines (after the first) rhyming with one of the 2 lines before
    meter_rate: float  # share of lines with 8..12 syllables (pentameter is 10)
    syllable_dev: float  # mean |syllables - 10|
    distinct3: float  # unique word-trigrams / all word-trigrams (1.0 = no repetition)
    repeated_lines: float  # share of lines that are exact repeats of an earlier line
    sound_variety: float = 1.0  # unique line-ending SOUNDS / lines (low = every line ends in "-ee": be/see/thee)

    def to_dict(self) -> dict:
        return asdict(self)


def analyse(text: str) -> VerseStats:
    lines = verse_lines(text)
    n = len(lines)
    if n == 0:
        return VerseStats(0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0)
    ends = [last_word(l) for l in lines]
    rhymed = 0
    for i in range(1, n):
        if any(rhymes(ends[i], ends[j]) for j in range(max(0, i - 2), i)):
            rhymed += 1
    sylls = [sum(syllables(w) for w in WORD.findall(l)) for l in lines]
    meter = sum(8 <= s <= 12 for s in sylls) / n
    dev = sum(abs(s - 10) for s in sylls) / n
    words = [normalise(w) for w in WORD.findall(" ".join(lines))]
    tri = list(zip(words, words[1:], words[2:]))
    distinct3 = len(set(tri)) / len(tri) if tri else 1.0
    seen, rep = set(), 0
    for l in lines:
        key = l.lower()
        rep += key in seen
        seen.add(key)
    sounds = {rhyme_key(e) or normalise(e) for e in ends if e}
    return VerseStats(n, rhymed / (n - 1) if n > 1 else 0.0, meter, dev, distinct3, rep / n, len(sounds) / n)


def have_cmu() -> bool:
    return _HAVE_CMU
