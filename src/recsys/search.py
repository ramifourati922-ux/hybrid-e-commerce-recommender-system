"""Free-text product search: BM25, multilingual vectors, or both."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import scipy.sparse as sp

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
MODES = ("vector", "bm25", "hybrid")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if len(t) > 1 or t.isdigit()]


class BM25:
    """Term weights are precomputed, so a query is a sum of a few sparse columns."""

    def __init__(self, weights: sp.csc_matrix, vocab: dict[str, int]) -> None:
        self.weights, self.vocab = weights, vocab

    @classmethod
    def fit(cls, texts: list[str], k1: float = 1.2, b: float = 0.75) -> BM25:
        vocab: dict[str, int] = {}
        rows, cols, tf = [], [], []
        for i, text in enumerate(texts):
            for term, n in Counter(tokenize(text)).items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                tf.append(n)
        m = sp.csr_matrix((np.array(tf, dtype=np.float32), (rows, cols)), shape=(len(texts), len(vocab)))
        length = np.asarray(m.sum(1)).ravel()
        df = np.bincount(m.indices, minlength=len(vocab))
        idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length / max(length.mean(), 1e-9))
        r = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
        m.data = (idf[m.indices] * m.data * (k1 + 1) / (m.data + norm[r])).astype(np.float32)
        return cls(m.tocsc(), vocab)

    def score(self, query: str) -> np.ndarray:
        out = np.zeros(self.weights.shape[0], dtype=np.float32)
        for term in set(tokenize(query)):
            j = self.vocab.get(term)
            if j is not None:
                a, b = self.weights.indptr[j], self.weights.indptr[j + 1]
                out[self.weights.indices[a:b]] += self.weights.data[a:b]
        return out


def fuse(rankings: list[np.ndarray], k: int, c: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Reciprocal-rank fusion."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[int(i)] = score.get(int(i), 0.0) + 1.0 / (c + r + 1)
    best = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return np.array([i for i, _ in best], dtype=int), np.array([s for _, s in best], dtype=float)
