"""Two-stage hybrid: candidate generation -> features -> LambdaRank -> post-processing."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.config import DAY, N_CANDIDATES, SEED
from recsys.data.split import Histories, Interactions
from recsys.models.generators import (
    ALS,
    NEG,
    CategoryPopularity,
    Generator,
    ItemKNN,
    Popularity,
    Semantic,
    mask_seen,
    top_k,
    trending,
)

SOURCES = ("als", "knn", "semantic", "trending", "category")
# No price: it was crawled in 2023 and a missing price reveals that an item had stopped selling by then,
# which leaks the test period (see docs/evaluation.md).
FEATURES = (
    *(f"{s}_score" for s in SOURCES),
    *(f"{s}_rr" for s in SOURCES),  # reciprocal rank inside the generator, 0 if not retrieved by it
    "n_sources",
    "max_sim_recent",  # closest single item among the last 20 the user liked
    "pop_log",
    "trend_log",
    "trend_ratio",
    "item_age_days",
    "item_mean_rating",
    "cat_share",  # share of the user's (recency-weighted) history in the item's category
    "cat_days_since",  # days since the user last bought in that category
    "user_n",
    "user_recency_days",
)
# Prior knowledge for the ranker: more similarity, trend or popularity never lowers the score by itself.
INCREASING = {
    *(f"{s}_score" for s in SOURCES),
    *(f"{s}_rr" for s in SOURCES),
    "max_sim_recent",
    "trend_log",
    "cat_share",
    "item_mean_rating",
}
CHUNK = 64  # users scored at once; keeps peak memory near 1 GB with 4 workers


@dataclass
class ItemStats:
    """Item-side features, computed from the log before the cutoff only."""

    count: np.ndarray
    trend: np.ndarray
    age_days: np.ndarray
    mean_rating: np.ndarray
    cat: np.ndarray
    cat_names: list[str]
    consumable: np.ndarray

    @classmethod
    def build(cls, past: Interactions, items: pd.DataFrame, now: int, trend: np.ndarray) -> ItemStats:
        n = past.n_items
        count = np.bincount(past.item, minlength=n)
        rating_sum = np.bincount(past.item, weights=past.rating, minlength=n)
        prior = float(past.rating.mean())
        first = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(first, past.item, past.ts)
        launch = items.available_ts.to_numpy()
        born = np.where((launch > 0) & (launch < first), launch, first)
        codes = items.category.astype("category").cat
        return cls(
            count=count.astype(np.float32),
            trend=trend,
            # An item never seen before the cutoff has age 0: its launch date may lie in the future.
            age_days=np.maximum(now - np.minimum(born, now), 0).astype(np.float32) / DAY,
            mean_rating=((rating_sum + 5 * prior) / (count + 5)).astype(np.float32),
            cat=codes.codes.to_numpy().astype(np.int32),
            cat_names=[str(c) for c in codes.categories],
            consumable=items.consumable.to_numpy(dtype=bool),
        )


@dataclass
class Candidates:
    """Flat table of (user row, item) pairs with their feature matrix, grouped by user."""

    row: np.ndarray
    item: np.ndarray
    X: np.ndarray
    n_users: int

    @property
    def groups(self) -> np.ndarray:
        return np.bincount(self.row, minlength=self.n_users)

    def retrieved_by(self, j: int) -> list[str]:
        rr = self.X[j, len(SOURCES) : 2 * len(SOURCES)]
        return [s for s, v in zip(SOURCES, rr, strict=True) if v > 0]


class CandidateStage:
    def __init__(self, als: ALS, knn: ItemKNN, semantic: Semantic, stats: ItemStats) -> None:
        self.als, self.knn, self.semantic, self.stats = als, knn, semantic, stats
        self.category = CategoryPopularity(stats.trend, stats.cat)
        self.trend = Popularity.from_scores(stats.trend)
        self.generators: dict[str, Generator] = {
            "als": als,
            "knn": knn,
            "semantic": semantic,
            "trending": self.trend,
            "category": self.category,
        }

    @classmethod
    def fit(
        cls, past: Interactions, now: int, items: pd.DataFrame, emb: np.ndarray, params: dict, k_core: int = 5
    ) -> CandidateStage:
        ui = past.k_core(k_core)
        stats = ItemStats.build(past, items, now, trending(past, now).scores)
        return cls(
            ALS.fit(ui, **params.get("als", {})),
            ItemKNN.fit(ui, **params.get("knn", {})),
            Semantic(emb, **params.get("semantic", {})),
            stats,
        )

    def scores(self, hist: Histories, allowed: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Dense scores of every generator, already-bought (or not allowed) items removed."""
        out = {}
        for name, g in self.generators.items():
            s = mask_seen(g.score(hist), hist, self.stats.consumable)
            if allowed is not None:
                s[:, ~allowed] = NEG
            out[name] = s
        return out

    def candidates(self, hist: Histories, scores: dict[str, np.ndarray], n: int = N_CANDIDATES) -> Candidates:
        n_users, n_items = len(hist), self.stats.count.shape[0]
        tops = {s: top_k(scores[s], n)[0] for s in SOURCES}
        keys = []
        for t in tops.values():
            r, c = np.nonzero(t >= 0)
            keys.append(r * n_items + t[r, c])
        flat = np.unique(np.concatenate(keys)).astype(np.int64)
        row, item = flat // n_items, flat % n_items
        X = np.zeros((len(flat), len(FEATURES)), dtype=np.float32)
        for j, s in enumerate(SOURCES):
            v = scores[s][row, item]
            X[:, j] = np.where(np.isfinite(v), v, 0)
            r, c = np.nonzero(tops[s] >= 0)
            X[np.searchsorted(flat, r * n_items + tops[s][r, c]), len(SOURCES) + j] = 1.0 / (c + 1)
        self._context(X, row, item, hist)
        return Candidates(row, item, X, n_users)

    def _context(self, X: np.ndarray, row: np.ndarray, item: np.ndarray, hist: Histories) -> None:
        st, n_users = self.stats, len(hist)
        col = {f: j for j, f in enumerate(FEATURES)}
        X[:, col["n_sources"]] = (X[:, len(SOURCES) : 2 * len(SOURCES)] > 0).sum(1)

        starts = np.searchsorted(row, np.arange(n_users + 1))
        for u in range(n_users):
            a, b = hist.indptr[u], hist.indptr[u + 1]
            liked = hist.items[a:b][hist.positive[a:b]][-20:]
            if len(liked):
                block = slice(starts[u], starts[u + 1])
                sims = self.semantic.emb[item[block]] @ self.semantic.emb[liked].T
                X[block, col["max_sim_recent"]] = sims.max(1)

        # Relative to the current best-seller: absolute volumes drift between cutoffs.
        X[:, col["pop_log"]] = np.log1p(st.count[item]) - np.log1p(st.count.max())
        X[:, col["trend_log"]] = np.log1p(st.trend[item]) - np.log1p(st.trend.max())
        X[:, col["trending_score"]] /= max(float(st.trend.max()), 1e-9)
        X[:, col["trend_ratio"]] = st.trend[item] / (st.count[item] + 1)
        X[:, col["item_age_days"]] = st.age_days[item]
        X[:, col["item_mean_rating"]] = st.mean_rating[item]

        h_rows = hist.rows
        shares = self.category.shares(hist)
        shares[hist.lengths == 0] = 0
        X[:, col["cat_share"]] = shares[row, st.cat[item]]
        last = np.full((n_users, len(st.cat_names)), -np.inf)
        np.maximum.at(last, (h_rows, st.cat[hist.items]), hist.ts.astype(np.float64))
        since = (hist.now[:, None] - last) / DAY
        X[:, col["cat_days_since"]] = np.where(np.isfinite(since), since, np.nan)[row, st.cat[item]]
        X[:, col["user_n"]] = hist.lengths[row]
        X[:, col["user_recency_days"]] = np.nanmin(np.where(np.isfinite(since), since, 1e9), axis=1).clip(
            max=1e4
        )[row]
        X[~np.isfinite(X)] = np.nan


def chunks(hist: Histories, size: int = CHUNK) -> Iterator[tuple[int, Histories]]:
    for s in range(0, len(hist), size):
        yield s, hist.slice(s, min(s + size, len(hist)))


def parallel_map(fn, hist: Histories, workers: int = 4) -> list:
    """Run fn(start, chunk) over user chunks. BLAS is limited so that threads do not fight."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(2, "blas"), ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda sc: fn(*sc), chunks(hist)))


def final_scores(ranker: Ranker, X: np.ndarray) -> np.ndarray:
    """Ranker score, except for users without any history, who get the trending order.

    With nothing to personalise, the ranker did not beat plain trending on validation (reports/ranker.json).
    """
    s = ranker.predict(X)
    new = X[:, FEATURES.index("user_n")] == 0
    if new.any():
        trend = X[new, FEATURES.index("trending_score")]
        s[new] = np.log(trend + 1e-4) + 1e-3 * X[new, FEATURES.index("category_score")]
    return s


class Ranker:
    """LightGBM LambdaRank over the candidate features."""

    def __init__(self, booster) -> None:
        self.booster = booster

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        groups_val: np.ndarray | None = None,
        params: dict | None = None,
        rounds: int = 600,
    ) -> Ranker:
        import lightgbm as lgb

        p = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 5.0,
            "lambdarank_truncation_level": 20,
            "monotone_constraints": [int(f in INCREASING) for f in FEATURES],
            "seed": SEED,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 8,
            "verbose": -1,
            **(params or {}),
        }
        train = lgb.Dataset(X, y, group=groups, feature_name=list(FEATURES))
        if X_val is None:
            return cls(lgb.train(p, train, rounds))
        val = lgb.Dataset(X_val, y_val, group=groups_val, reference=train)
        stop = lgb.early_stopping(40, verbose=False)
        return cls(lgb.train(p, train, rounds, valid_sets=[val], callbacks=[stop]))

    @classmethod
    def load(cls, path: str) -> Ranker:
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=path))

    def predict(self, X: np.ndarray, threads: int = 1) -> np.ndarray:
        return np.asarray(self.booster.predict(X, num_threads=threads), dtype=np.float32)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Per-feature SHAP values (the last column is the bias)."""
        return np.asarray(self.booster.predict(X, pred_contrib=True, num_threads=1))

    def importance(self) -> dict[str, float]:
        gain = self.booster.feature_importance("gain")
        return dict(sorted(zip(FEATURES, (gain / gain.sum()).tolist(), strict=True), key=lambda kv: -kv[1]))
