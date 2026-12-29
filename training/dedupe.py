"""Text normalization and near-duplicate detection (FR-MDL-02 task 7.1f: no overlap with EV-1/EV-2).

`normalize` lowercases, folds unicode, maps number words to digits and strips punctuation, so
"Move the car two meters left!" == "move the car 2 meters left". `NearDupIndex` finds the most similar
indexed text by max(Jaccard of word sets, Jaccard of word 3-gram shingles), using an inverted index
on the less frequent words for candidates. Deterministic.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

from training.common import NUMBER_WORDS

NEAR_DUP_THRESHOLD = 0.8
_WORD_TO_DIGIT = {w: str(i) for i, w in enumerate(NUMBER_WORDS)}
_PUNCT = re.compile(r"[^a-z0-9°%\s]")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower().replace("-", " ")
    t = _PUNCT.sub(" ", t)
    words = [_WORD_TO_DIGIT.get(w, w) for w in t.split()]
    return " ".join(words)


def word_set(norm: str) -> frozenset[str]:
    return frozenset(norm.split())


def shingles(norm: str, k: int = 3) -> frozenset[str]:
    w = norm.split()
    if len(w) < k:
        return frozenset([" ".join(w)])
    return frozenset(" ".join(w[i : i + k]) for i in range(len(w) - k + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def similarity(a: str, b: str) -> float:
    na, nb = normalize(a), normalize(b)
    return max(jaccard(word_set(na), word_set(nb)), jaccard(shingles(na), shingles(nb)))


class NearDupIndex:
    def __init__(self, texts: Iterable[str] = (), *, frequent: int = 25) -> None:
        self.norms: list[str] = []
        self.words: list[frozenset[str]] = []
        self.shingles: list[frozenset[str]] = []
        self.exact: dict[str, int] = {}
        self.postings: dict[str, list[int]] = {}
        self.df: Counter[str] = Counter()
        self.frequent = frequent
        self._stop: frozenset[str] | None = None
        for t in texts:
            self.add(t)

    def add(self, text: str) -> int:
        n = normalize(text)
        i = len(self.norms)
        self.norms.append(n)
        ws = word_set(n)
        self.words.append(ws)
        self.shingles.append(shingles(n))
        self.exact.setdefault(n, i)
        for w in ws:
            self.postings.setdefault(w, []).append(i)
            self.df[w] += 1
        self._stop = None
        return i

    def _stopwords(self) -> frozenset[str]:
        if self._stop is None:
            self._stop = frozenset(w for w, _ in self.df.most_common(self.frequent))
        return self._stop

    def best(self, text: str) -> tuple[float, int | None]:
        """(similarity, index) of the closest indexed text (1.0 for an exact normalized match)."""
        n = normalize(text)
        if n in self.exact:
            return 1.0, self.exact[n]
        ws, sh = word_set(n), shingles(n)
        stop = self._stopwords()
        keys = [w for w in ws if w not in stop] or list(ws)
        cands: set[int] = set()
        for w in keys:
            cands.update(self.postings.get(w, ()))
        best, arg = 0.0, None
        for i in sorted(cands):
            s = max(jaccard(ws, self.words[i]), jaccard(sh, self.shingles[i]))
            if s > best:
                best, arg = s, i
        return best, arg

    def is_dup(self, text: str, threshold: float = NEAR_DUP_THRESHOLD) -> bool:
        return self.best(text)[0] >= threshold
