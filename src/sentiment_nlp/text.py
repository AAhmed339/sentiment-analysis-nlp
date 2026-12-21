"""Text preprocessing: tokenization, vocabulary, encoding and padding.

The same rules are re-implemented in ``docs/app.js`` for the browser demo, so any
change here must be mirrored there (``tests/test_web_parity.py`` checks it).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

_NEGATION = re.compile(r"n't\b")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


def tokenize(text: str) -> list[str]:
    """Lower-case, expand ``n't`` to ``not``, strip punctuation and split on whitespace.

    Keeping negation as its own token matters for sentiment: "isn't good" becomes
    ``["is", "not", "good"]`` instead of the meaningless ``["isnt", "good"]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    text = text.lower().replace("\u2019", "'")
    text = _NEGATION.sub(" not", text)
    text = _NON_ALNUM.sub(" ", text)
    return text.split()


class Vocab:
    """Word-to-index mapping with reserved ``<PAD>`` (0) and ``<UNK>`` (1) ids."""

    def __init__(self, itos: list[str]):
        if itos[:2] != [PAD_TOKEN, UNK_TOKEN]:
            raise ValueError("vocabulary must start with <PAD>, <UNK>")
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        if len(self.stoi) != len(self.itos):
            raise ValueError("vocabulary contains duplicate tokens")

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1, max_size: int | None = None) -> Vocab:
        """Build from training texts only (never from validation/test, to avoid leakage)."""
        counter = Counter()
        for text in texts:
            counter.update(tokenize(text))
        words = [w for w, c in counter.items() if c >= min_freq]
        # Most frequent first, ties broken alphabetically for reproducibility.
        words.sort(key=lambda w: (-counter[w], w))
        if max_size is not None:
            words = words[: max(0, max_size - 2)]
        return cls([PAD_TOKEN, UNK_TOKEN, *words])

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, word: str) -> bool:
        return word in self.stoi

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def to_list(self) -> list[str]:
        return list(self.itos)


def pad_or_truncate(ids: list[int], max_len: int, pad_id: int = 0) -> list[int]:
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [pad_id] * (max_len - len(ids))
