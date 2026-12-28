"""Reasons that are true by construction.

The re-ranker score is split over its features with SHAP values, and features are grouped by the generator
they describe. The reason shown is a group that pushed the item up, *among the generators that actually
retrieved it*: the strongest personal one if it is material, otherwise the strongest overall. The item
quoted ("because you bought X") is the history item with the largest contribution to that generator's
score, not a guess.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recsys.config import TREND_WINDOW_DAYS
from recsys.data.split import Histories
from recsys.models.hybrid import FEATURES, SOURCES, CandidateStage

FAMILIES = {
    "als": ("als_score", "als_rr"),
    "knn": ("knn_score", "knn_rr"),
    "semantic": ("semantic_score", "semantic_rr", "max_sim_recent"),
    "trending": ("trending_score", "trending_rr", "trend_log", "trend_ratio"),
    "category": ("category_score", "category_rr", "cat_share", "cat_days_since"),
}
# Nearly every good candidate is trending, so that alone says little about *this* customer. A personal reason
# is preferred when it is real: a positive push, worth at least this fraction of the trend's push.
PERSONAL_MIN = 0.25
FAMILY_COLS = {s: [FEATURES.index(f) for f in cols] for s, cols in FAMILIES.items()}


@dataclass
class Reason:
    source: str
    text: str
    evidence_item: int | None = None


def _short(title: str, n: int = 60) -> str:
    return title if len(title) <= n else title[: n - 1].rsplit(" ", 1)[0] + "…"


def pick_source(x: np.ndarray, shap: np.ndarray) -> str:
    retrieved = [s for j, s in enumerate(SOURCES) if x[len(SOURCES) + j] > 0]
    if x[FEATURES.index("user_n")] == 0:  # ranked by trend, not by the model: no SHAP values to read
        return "trending" if "trending" in retrieved else retrieved[0]
    push = {s: float(shap[FAMILY_COLS[s]].sum()) for s in retrieved}
    personal = {s: v for s, v in push.items() if s != "trending" and v > 0}
    if personal:
        best = max(personal, key=lambda s: personal[s])
        if personal[best] >= PERSONAL_MIN * push.get("trending", 0.0):
            return best
    return max(retrieved, key=lambda s: push[s])


def evidence(source: str, item: int, hist: Histories, stage: CandidateStage) -> int | None:
    """The liked history item that contributed most to this generator's score of `item`."""
    liked = hist.items[hist.positive]
    if source == "als":
        liked = liked[stage.als.known[liked]]
        parts = stage.als.contributions(liked, item) if len(liked) else np.array([])
    elif source in ("knn", "semantic"):
        gen = stage.knn if source == "knn" else stage.semantic
        w = hist.weights(gen.half_life)
        liked, weight = w.indices, w.data
        if source == "knn":
            parts = weight * np.asarray(stage.knn.sim[liked][:, [item]].todense()).ravel()
        else:
            parts = weight * (stage.semantic.emb[liked] @ stage.semantic.emb[item])
    else:
        return None
    return int(liked[parts.argmax()]) if len(parts) and parts.max() > 0 else None


def explain(
    item: int,
    x: np.ndarray,
    shap: np.ndarray,
    hist: Histories,
    stage: CandidateStage,
    titles: np.ndarray,
    verb: str = "bought",
) -> Reason:
    source = pick_source(x, shap)
    ref = evidence(source, item, hist, stage)
    category = stage.stats.cat_names[stage.stats.cat[item]].split(" > ")
    cat = " ".join(category) if category != ["Unknown"] else "this shop"
    if source == "knn" and ref is not None:
        return Reason(
            source, f"Because you {verb} “{_short(titles[ref])}”: also bought by the same customers", ref
        )
    if source == "als" and ref is not None:
        return Reason(source, f"Because you {verb} “{_short(titles[ref])}”: liked by similar customers", ref)
    if source == "semantic" and ref is not None:
        return Reason(source, f"Similar to “{_short(titles[ref])}” (product description)", ref)
    if source == "category":
        share = float(x[FEATURES.index("cat_share")])
        if share >= 0.01:
            return Reason(
                source,
                f"Popular in {cat}, {share:.0%} of your recent purchases"
                if verb == "bought"
                else f"Popular in {cat}, a category you looked at",
            )
        return Reason(source, f"Popular in {cat} in the last {TREND_WINDOW_DAYS} days")
    if source == "trending":
        return Reason(source, f"Trending: popular in the last {TREND_WINDOW_DAYS} days")
    return Reason(source, "Matches your overall purchase profile")
