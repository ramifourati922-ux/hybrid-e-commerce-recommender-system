"""Diversity (MMR) and business rules, applied to the re-ranked list of one user."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rules:
    mmr_lambda: float = 0.9  # 1 = relevance only, 0 = diversity only
    category_cap: float = 0.6  # at most this share of the list from one category
    pool: int = 60  # how many re-ranked candidates MMR chooses from
    new_item_slots: int = 0  # positions reserved for items without any interaction (exploration)


def select(
    items: np.ndarray,
    scores: np.ndarray,
    emb: np.ndarray,
    cat: np.ndarray,
    k: int,
    rules: Rules,
    in_stock: np.ndarray | None = None,
    is_new: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy MMR. Returns positions into `items`, best first.

    The cap is a preference, not a reason to return a short list: it is lifted if nothing else is left.
    """
    order = np.argsort(-scores, kind="stable")
    if in_stock is not None:
        order = order[in_stock[items[order]]]
    pool = order[: max(rules.pool, 3 * k)]
    fresh = np.array([], dtype=int)
    if rules.new_item_slots and is_new is not None:
        fresh = order[is_new[items[order]]][: rules.new_item_slots]
        pool = pool[~np.isin(pool, fresh)]
    n_main = min(k, len(order)) - len(fresh)
    if len(pool) == 0 or n_main <= 0:
        return fresh[:k]

    rel = scores[pool]
    span = float(rel.max() - rel.min())
    rel = (rel - rel.min()) / span if span > 0 else np.ones_like(rel)
    vec, cats = emb[items[pool]], cat[items[pool]]
    cap = max(1, int(np.ceil(rules.category_cap * k)))
    used = np.zeros(int(cats.max()) + 1, dtype=int)
    free = np.ones(len(pool), dtype=bool)
    closest = np.zeros(len(pool), dtype=np.float32)
    chosen: list[int] = []
    while len(chosen) < n_main and free.any():
        ok = free & (used[cats] < cap)
        if not ok.any():
            ok = free
        value = np.where(ok, rules.mmr_lambda * rel - (1 - rules.mmr_lambda) * closest, -np.inf)
        j = int(value.argmax())
        chosen.append(j)
        free[j] = False
        used[cats[j]] += 1
        closest = np.maximum(closest, vec @ vec[j])
    return np.concatenate([pool[chosen], fresh]).astype(int)[:k]
