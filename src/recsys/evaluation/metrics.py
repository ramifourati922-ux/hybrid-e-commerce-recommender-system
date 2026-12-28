"""Ranking and beyond-accuracy metrics. Every model is scored by `evaluate`, and only by it.

Recommendations are an int array (n_users, K) of item indices, best first, padded with -1.
Relevance is binary. Accuracy metrics are averaged over users with at least one target.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

ACCURACY = ("recall", "ndcg", "map", "hitrate", "mrr")


def hit_matrix(recs: np.ndarray, targets: sp.csr_matrix) -> np.ndarray:
    """hits[u, r] is True when the item at rank r of user u is one of the user's targets."""
    n, k = recs.shape
    hits = np.zeros((n, k), dtype=bool)
    rows, cols = np.nonzero(recs >= 0)
    if len(rows):
        binary = targets.astype(bool).astype(np.int8).tocsr()
        hits[rows, cols] = np.asarray(binary[rows, recs[rows, cols]]).ravel() > 0
    return hits


def per_user_accuracy(recs: np.ndarray, targets: sp.csr_matrix, k: int) -> dict[str, np.ndarray]:
    """Per-user metrics at K.

    recall = hits / |targets|;  ndcg = DCG / DCG of the best possible top K;
    map = sum of precision@rank over hits / min(|targets|, K);
    hitrate = any hit;  mrr = 1 / rank of the first hit (0 if none in the top K).
    """
    targets = targets.tocsr()
    n_rel = np.diff(targets.indptr)
    if (n_rel == 0).any():
        raise ValueError("every evaluated user needs at least one target item")
    if recs.shape[1] < k:
        raise ValueError(f"need at least {k} recommendation slots, got {recs.shape[1]}")
    hits = hit_matrix(recs[:, :k], targets).astype(np.float64)
    ranks = np.arange(1, k + 1)
    disc = 1.0 / np.log2(ranks + 1)
    ideal = np.concatenate([[0.0], np.cumsum(disc)])[np.minimum(n_rel, k)]
    precision = np.cumsum(hits, axis=1) / ranks
    return {
        "recall": hits.sum(1) / n_rel,
        "ndcg": (hits * disc).sum(1) / ideal,
        "map": (precision * hits).sum(1) / np.minimum(n_rel, k),
        "hitrate": (hits.sum(1) > 0).astype(np.float64),
        "mrr": (hits / ranks).max(1),
    }


def coverage(recs: np.ndarray, n_catalogue: int) -> float:
    """Share of the catalogue that appears in at least one user's list."""
    return len(np.unique(recs[recs >= 0])) / n_catalogue


def intra_list_diversity(recs: np.ndarray, emb: np.ndarray) -> float:
    """Mean pairwise cosine *distance* inside each list (emb rows must be L2-normalised)."""
    out = []
    for start in range(0, len(recs), 2048):
        block = recs[start : start + 2048]
        ok = block >= 0
        v = emb[np.where(ok, block, 0)].astype(np.float32) * ok[..., None]
        n = ok.sum(1)
        pair_sum = (v.sum(1) ** 2).sum(1) - (v**2).sum((1, 2))  # sum over ordered pairs i != j
        good = n > 1
        out.append(1 - pair_sum[good] / (n[good] * (n[good] - 1)))
    values = np.concatenate(out) if out else np.array([])
    return float(values.mean()) if len(values) else float("nan")


def novelty(recs: np.ndarray, item_counts: np.ndarray, n_users: int) -> float:
    """Mean self-information -log2 p(item), p = (count + 1) / (n_users + 1)."""
    info = -np.log2((item_counts + 1) / (n_users + 1))
    shown = recs[recs >= 0]
    return float(info[shown].mean()) if len(shown) else float("nan")


def head_share(recs: np.ndarray, item_counts: np.ndarray, top: float = 0.01) -> float:
    """Popularity bias: share of recommended slots taken by the top 1% most popular items."""
    n_head = max(1, int(np.ceil(len(item_counts) * top)))
    is_head = np.zeros(len(item_counts), dtype=bool)
    is_head[np.argsort(-item_counts, kind="stable")[:n_head]] = True
    shown = recs[recs >= 0]
    return float(is_head[shown].mean()) if len(shown) else float("nan")


def evaluate(
    recs: np.ndarray,
    targets: sp.csr_matrix,
    item_counts: np.ndarray,
    n_train_users: int,
    emb: np.ndarray | None = None,
    ks: Sequence[int] = (10, 20),
) -> dict[str, float]:
    """The one evaluation function shared by all models."""
    if recs.shape[0] != targets.shape[0]:
        raise ValueError("recs and targets must describe the same users")
    out: dict[str, float] = {"n_users": float(recs.shape[0])}
    for k in ks:
        top = recs[:, :k]
        for name, values in per_user_accuracy(recs, targets, k).items():
            out[f"{name}@{k}"] = float(values.mean())
        out[f"coverage@{k}"] = coverage(top, len(item_counts))
        out[f"novelty@{k}"] = novelty(top, item_counts, n_train_users)
        out[f"head_share@{k}"] = head_share(top, item_counts)
        if emb is not None:
            out[f"diversity@{k}"] = intra_list_diversity(top, emb)
    return out


def bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Paired bootstrap over users: mean(a - b) with its 95% confidence interval."""
    rng = np.random.default_rng(seed)
    d = a - b
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
