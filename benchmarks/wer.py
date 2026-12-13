# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""Word error rate: Whisper's English normalizer on both texts, then word edits (jiwer).
Corpus WER = all edits / all reference words."""

from __future__ import annotations

import functools
from dataclasses import dataclass

ABOVE = 0.5  # a sample this wrong counts in n_above_50, and leaves wer_below_50


@functools.lru_cache(maxsize=1)
def _english():
    from whisper_normalizer.english import EnglishTextNormalizer  # Whisper's normalizer, without torch

    return EnglishTextNormalizer()


def normalize(text: str) -> str:
    return _english()(text)


@dataclass
class Edits:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_words(self) -> int:
        return self.substitutions + self.deletions + self.hits

    @property
    def wer(self) -> float:
        return self.errors / self.ref_words if self.ref_words else 0.0


def score(ref: str, hyp: str) -> Edits | None:
    """Edits of hyp against ref after normalization; None when nothing of ref is left."""
    from jiwer import process_words

    r, h = normalize(ref), normalize(hyp)
    if not r:
        return None
    m = process_words(r, h)
    return Edits(m.substitutions, m.deletions, m.insertions, m.hits)


def corpus(edits: list[Edits]) -> dict:
    """Corpus WER, and the same without the samples above ABOVE."""
    def micro(es):
        words = sum(e.ref_words for e in es)
        return sum(e.errors for e in es) / words if words else 0.0

    ok = [e for e in edits if e.wer <= ABOVE]
    return dict(wer=micro(edits), wer_below_50=micro(ok), n_above_50=len(edits) - len(ok), scored=len(edits))
