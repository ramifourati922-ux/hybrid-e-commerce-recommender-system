"""Candidate generators.

Each generator maps a batch of *histories* to a dense (n_users, n_items) score matrix, where -inf means
"cannot recommend this item". Working from histories rather than user ids lets the same code serve known
users, one-click visitors and anonymous sessions.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import scipy.sparse as sp

from recsys.config import DAY, PROFILE_HALF_LIFE_DAYS, TREND_HALF_LIFE_DAYS, TREND_WINDOW_DAYS
from recsys.data.split import Histories, Interactions

NEG = -np.inf


class Generator(Protocol):
    def score(self, hist: Histories) -> np.ndarray: ...


def _mask_zeros(s: np.ndarray) -> np.ndarray:
    s[s <= 0] = NEG
    return s


class Popularity:
    """Global count of positives; with a half-life, recent positives weigh more."""

    def __init__(
        self,
        log: Interactions,
        now: int,
        half_life_days: float | None = None,
        window_days: float | None = None,
    ) -> None:
        age = (now - log.ts) / DAY
        w = log.positive.astype(np.float64)
        if half_life_days:
            w = w * np.exp2(-age / half_life_days)
        if window_days:
            w = w * (age <= window_days)
        self.scores = np.bincount(log.item, weights=w, minlength=log.n_items).astype(np.float32)

    @classmethod
    def from_scores(cls, scores: np.ndarray) -> Popularity:
        new = object.__new__(cls)
        new.scores = scores
        return new

    def score(self, hist: Histories) -> np.ndarray:
        return _mask_zeros(np.repeat(self.scores[None], len(hist), axis=0))


def trending(log: Interactions, now: int) -> Popularity:
    return Popularity(log, now, TREND_HALF_LIFE_DAYS, TREND_WINDOW_DAYS)


class CategoryPopularity:
    """Trending items inside the categories the user buys from, weighted by the user's category mix.

    Users without history get the leader of each category first, categories ordered by their own trend.
    """

    def __init__(self, trend: np.ndarray, item_cat: np.ndarray) -> None:
        self.trend, self.item_cat = trend, item_cat
        self.n_cats = int(item_cat.max()) + 1
        self.onehot = sp.csr_matrix(
            (np.ones(len(item_cat), dtype=np.float32), (np.arange(len(item_cat)), item_cat)),
            shape=(len(item_cat), self.n_cats),
        )
        cat_max = np.zeros(self.n_cats, dtype=np.float32)
        np.maximum.at(cat_max, item_cat, trend)
        self.within = trend / np.maximum(cat_max[item_cat], 1e-9)  # 1.0 for the leader of its category
        cat_sum = np.bincount(item_cat, weights=trend, minlength=self.n_cats)
        self.cat_prior = (cat_sum / max(cat_sum.sum(), 1e-9)).astype(np.float32)

    def shares(self, hist: Histories) -> np.ndarray:
        m = np.asarray((hist.weights(PROFILE_HALF_LIFE_DAYS) @ self.onehot).todense())
        total = m.sum(1, keepdims=True)
        return np.where(total > 0, m / np.maximum(total, 1e-12), self.cat_prior[None])

    def score(self, hist: Histories) -> np.ndarray:
        return _mask_zeros((self.shares(hist)[:, self.item_cat] * self.within).astype(np.float32))


class ItemKNN:
    """Cosine similarity on co-interactions, shrunk towards 0 for rare pairs, top-N neighbours kept."""

    def __init__(self, sim: sp.csr_matrix, half_life_days: float | None) -> None:
        self.sim, self.half_life = sim, half_life_days

    @classmethod
    def fit(
        cls,
        ui: sp.csr_matrix,
        n_neighbours: int = 100,
        shrink: float = 10.0,
        half_life_days: float | None = 365.0,
    ) -> ItemKNN:
        co = (ui.T @ ui).tocsr().astype(np.float32)
        count = co.diagonal()
        rows = np.repeat(np.arange(co.shape[0]), np.diff(co.indptr))
        co.data /= np.sqrt(count[rows] * count[co.indices]) + shrink
        co.setdiag(0)
        co.eliminate_zeros()
        keep = np.zeros(co.nnz, dtype=bool)
        for i in np.flatnonzero(np.diff(co.indptr)):
            a, b = co.indptr[i], co.indptr[i + 1]
            if b - a <= n_neighbours:
                keep[a:b] = True
            else:
                keep[a + np.argpartition(-co.data[a:b], n_neighbours)[:n_neighbours]] = True
        rows = np.repeat(np.arange(co.shape[0]), np.diff(co.indptr))
        sim = sp.csr_matrix((co.data[keep], (rows[keep], co.indices[keep])), shape=co.shape)
        return cls(sim, half_life_days)

    def score(self, hist: Histories) -> np.ndarray:
        return _mask_zeros(np.asarray((hist.weights(self.half_life) @ self.sim).todense(), dtype=np.float32))


class ALS:
    """Implicit-feedback matrix factorisation. User vectors are *folded in* from the history at request time,

    x_u = (Y'Y + reg*I + (alpha - 1) * sum_h y_h y_h')^-1 * alpha * sum_h y_h

    (the convention of the `implicit` library: a positive has confidence alpha, everything else 1).
    A user needs one known item, not a retraining, to get collaborative recommendations.
    """

    def __init__(
        self, item_factors: np.ndarray, alpha: float, reg: float, gram: np.ndarray | None = None
    ) -> None:
        self.y = item_factors.astype(np.float32)
        self.alpha, self.reg = alpha, reg
        self.known = np.abs(self.y).sum(1) > 0
        # Passed explicitly when serving a subset of items: Y'Y must cover the full catalogue.
        self.gram = (
            gram
            if gram is not None
            else (self.y.T @ self.y).astype(np.float64) + reg * np.eye(self.y.shape[1])
        )

    @classmethod
    def fit(
        cls,
        ui: sp.csr_matrix,
        factors: int = 64,
        reg: float = 0.05,
        alpha: float = 10.0,
        iterations: int = 15,
        seed: int = 42,
    ) -> ALS:
        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        rows, cols = np.flatnonzero(np.diff(ui.indptr)), np.flatnonzero(np.bincount(ui.indices))
        with threadpool_limits(1, "blas"):
            m = AlternatingLeastSquares(
                factors=factors,
                regularization=reg,
                alpha=alpha,
                iterations=iterations,
                random_state=seed,
                num_threads=8,
            )
            m.fit(ui[rows][:, cols].tocsr(), show_progress=False)
        y = np.zeros((ui.shape[1], factors), dtype=np.float32)
        y[cols] = m.item_factors
        return cls(y, alpha, reg)

    def _known(self, hist: Histories, u: int) -> np.ndarray:
        a, b = hist.indptr[u], hist.indptr[u + 1]
        items = hist.items[a:b][hist.positive[a:b]]
        return items[self.known[items]]

    def user_vector(self, items: np.ndarray) -> np.ndarray:
        yh = self.y[items].astype(np.float64)
        return np.linalg.solve(self.gram + (self.alpha - 1) * yh.T @ yh, self.alpha * yh.sum(0))

    def contributions(self, items: np.ndarray, target: int) -> np.ndarray:
        """Exact split of the score of `target` over the history items (sums to the ALS score)."""
        yh = self.y[items].astype(np.float64)
        z = np.linalg.solve(self.gram + (self.alpha - 1) * yh.T @ yh, self.y[target].astype(np.float64))
        return self.alpha * yh @ z

    def score(self, hist: Histories) -> np.ndarray:
        x = np.zeros((len(hist), self.y.shape[1]), dtype=np.float32)
        ok = np.zeros(len(hist), dtype=bool)
        for u in range(len(hist)):
            items = self._known(hist, u)
            if len(items):
                x[u], ok[u] = self.user_vector(items), True
        s = x @ self.y.T
        s[:, ~self.known] = NEG
        s[~ok] = NEG
        return s


class BPR:
    """Bayesian Personalised Ranking. Needs a trained user vector; other users fall back to popularity."""

    def __init__(
        self, user_factors: np.ndarray, item_factors: np.ndarray, user_row: np.ndarray, fallback: Popularity
    ) -> None:
        self.x, self.y, self.user_row, self.fallback = user_factors, item_factors, user_row, fallback
        self.known = np.abs(item_factors).sum(1) > 0

    @classmethod
    def fit(
        cls,
        ui: sp.csr_matrix,
        fallback: Popularity,
        factors: int = 64,
        reg: float = 0.01,
        lr: float = 0.05,
        iterations: int = 100,
        seed: int = 42,
    ) -> BPR:
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        rows, cols = np.flatnonzero(np.diff(ui.indptr)), np.flatnonzero(np.bincount(ui.indices))
        m = BayesianPersonalizedRanking(
            factors=factors,
            regularization=reg,
            learning_rate=lr,
            iterations=iterations,
            random_state=seed,
            num_threads=8,
        )
        m.fit(ui[rows][:, cols].tocsr(), show_progress=False)
        y = np.zeros((ui.shape[1], m.item_factors.shape[1]), dtype=np.float32)
        y[cols] = m.item_factors
        user_row = np.full(ui.shape[0], -1)
        user_row[rows] = np.arange(len(rows))
        return cls(m.user_factors, y, user_row, fallback)

    def score_users(self, users: np.ndarray, hist: Histories) -> np.ndarray:
        s = self.fallback.score(hist)
        row = self.user_row[users]
        ok = row >= 0
        s[ok] = self.x[row[ok]] @ self.y.T
        s[np.ix_(ok, ~self.known)] = NEG
        return s


class Semantic:
    """Cosine between item text embeddings and the recency-weighted mean of the user's items."""

    def __init__(
        self,
        emb: np.ndarray,
        half_life_days: float = PROFILE_HALF_LIFE_DAYS,
        mean: np.ndarray | None = None,
        norm: np.ndarray | None = None,
    ) -> None:
        """With `mean`, `emb` is taken as already centred (the form saved in the model bundle)."""
        self.half_life = half_life_days
        emb = emb.astype(np.float32)
        # e5 vectors share a large common direction; removing it spreads the similarities out.
        self.mean = emb.mean(0) if mean is None else mean
        self.emb = self.center(emb) if mean is None else emb
        self.norm = np.linalg.norm(emb - self.mean, axis=1) if norm is None else norm

    def center(self, v: np.ndarray) -> np.ndarray:
        v = v - self.mean
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    def query_scores(self, q: np.ndarray) -> np.ndarray:
        """Item scores for a text query, in the order given by the original (not centred) e5 vectors.

        raw = norm * centred + mean, and mean . q is the same for every item, so it can be dropped.
        Centring helps item-to-item similarity but hurts queries (measured: see the README).
        """
        return self.norm * (self.emb @ q)

    def profiles(self, hist: Histories) -> np.ndarray:
        p = np.asarray(hist.weights(self.half_life) @ self.emb, dtype=np.float32)
        return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)

    def score(self, hist: Histories) -> np.ndarray:
        p = self.profiles(hist)
        s = p @ self.emb.T
        s[np.abs(p).sum(1) == 0] = NEG
        return s


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Best k per row as (items, scores); slots scored -inf are returned as item -1."""
    live = np.flatnonzero((scores > NEG).any(0))  # most generators can only reach a few thousand items
    if len(live) < scores.shape[1] // 2:
        if len(live) == 0:
            shape = (len(scores), min(k, scores.shape[1]))
            return np.full(shape, -1), np.full(shape, NEG, dtype=scores.dtype)
        items, val = top_k(scores[:, live], k) if len(live) > k else _sort_all(scores[:, live], k)
        return np.where(items >= 0, live[items], -1), val
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return _ordered(part, np.take_along_axis(scores, part, 1))


def _ordered(part: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((part, -val), axis=1)  # ties broken by item index: deterministic
    items, val = np.take_along_axis(part, order, 1), np.take_along_axis(val, order, 1)
    return np.where(np.isfinite(val), items, -1), val


def _sort_all(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fewer reachable items than k: sort them all and pad."""
    items, val = _ordered(np.broadcast_to(np.arange(scores.shape[1]), scores.shape), scores)
    pad = ((0, 0), (0, k - scores.shape[1]))
    return np.pad(items, pad, constant_values=-1), np.pad(val, pad, constant_values=NEG)


def mask_seen(scores: np.ndarray, hist: Histories, repeatable: np.ndarray | None = None) -> np.ndarray:
    """Never recommend what the user already bought, unless the item is a consumable."""
    rows, items = hist.rows, hist.items
    if repeatable is not None:
        keep = ~repeatable[items]
        rows, items = rows[keep], items[keep]
    scores[rows, items] = NEG
    return scores
