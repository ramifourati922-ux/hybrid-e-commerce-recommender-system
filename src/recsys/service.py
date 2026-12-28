"""Online recommender shared by the API and the demo app."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from recsys.bundle import Bundle, latest
from recsys.config import ARTIFACTS, MODEL_CACHE
from recsys.data.split import Histories, segment_of
from recsys.explain import explain
from recsys.models.encoder import TextEncoder
from recsys.models.generators import mask_seen, top_k
from recsys.models.hybrid import final_scores
from recsys.models.postprocess import select
from recsys.search import fuse

COMPARE = ("Popularity", "ALS", "Semantic", "Hybrid")


class Recommender:
    def __init__(self, bundle: Bundle, encoder: TextEncoder | None = None) -> None:
        self.b = bundle
        self.titles = bundle.items.title.to_numpy()
        # A few products are titled "." or "A": they match any off-topic query equally badly.
        self.unsearchable = bundle.items.title.str.len().to_numpy() < 3
        self.item_of = {a: i for i, a in enumerate(bundle.items.item_id)}
        self.records: list[dict[str, Any]] = [
            {str(k): v for k, v in r.items()}
            for r in bundle.items[["item_id", "title", "category", "price", "image"]].to_dict("records")
        ]
        for r in self.records:
            r["price"] = None if r["price"] != r["price"] else float(r["price"])
        self.index = faiss.IndexFlatIP(bundle.stage.semantic.emb.shape[1])
        self.index.add(bundle.stage.semantic.emb)
        self.encoder = encoder

    @classmethod
    def load(cls, path: Path | None = None) -> Recommender:
        has_encoder = (MODEL_CACHE / "e5-small" / "model_quantized.onnx").exists()
        return cls(Bundle.load(path or latest()), TextEncoder(max_len=64, threads=4) if has_encoder else None)

    # -- histories -------------------------------------------------------------------------------
    def user_history(self, user_id: str) -> Histories:
        u = int(np.searchsorted(self.b.user_ids, user_id))
        if u < len(self.b.user_ids) and self.b.user_ids[u] == user_id:
            return self.b.hist.slice(u, u + 1)
        return Histories.from_lists([[]], self.b.cutoff, len(self.titles))

    def session_history(self, item_ids: list[str]) -> Histories:
        known = [self.item_of[i] for i in dict.fromkeys(item_ids) if i in self.item_of]
        return Histories.from_lists([known], self.b.cutoff, len(self.titles))

    def item(self, i: int, **extra: Any) -> dict[str, Any]:
        return {**self.records[i], **extra}

    # -- recommendations -------------------------------------------------------------------------
    def recommend(
        self, hist: Histories, k: int = 10, verb: str = "bought", in_stock: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        stage = self.b.stage
        cand = stage.candidates(hist, stage.scores(hist))
        if not len(cand.item):
            return []
        s = final_scores(self.b.ranker, cand.X)
        pos = select(
            cand.item,
            s,
            stage.semantic.emb,
            stage.stats.cat,
            k,
            self.b.rules,
            in_stock,
            stage.stats.count == 0,
        )
        shap = self.b.ranker.contributions(cand.X[pos])
        out = []
        for j, p in enumerate(pos):
            i = int(cand.item[p])
            r = explain(i, cand.X[p], shap[j], hist, stage, self.titles, verb)
            out.append(
                self.item(
                    i,
                    score=float(s[p]),
                    reason=r.text,
                    reason_source=r.source,
                    sources=cand.retrieved_by(p),
                    because_of=None if r.evidence_item is None else self.records[r.evidence_item]["item_id"],
                )
            )
        return out

    def compare(self, hist: Histories, k: int = 10) -> dict[str, list[dict[str, Any]]]:
        """The same user under four strategies."""
        st = self.b.stage
        pop = np.where(self.b.popularity > 0, self.b.popularity, -np.inf)[None].astype(np.float32)
        out = {}
        for name, s in (
            ("Popularity", pop.copy()),
            ("ALS", st.als.score(hist)),
            ("Semantic", st.semantic.score(hist)),
        ):
            items, val = top_k(mask_seen(s, hist, st.stats.consumable), k)
            out[name] = [
                self.item(int(i), score=float(v)) for i, v in zip(items[0], val[0], strict=True) if i >= 0
            ]
        out["Hybrid"] = self.recommend(hist, k)
        return out

    def segment(self, hist: Histories) -> str:
        return str(segment_of(hist.lengths)[0])

    # -- item-to-item and search -----------------------------------------------------------------
    def similar(self, item_id: str, k: int = 10) -> list[dict[str, Any]]:
        i = self.item_of[item_id]
        s, idx = self.index.search(self.b.stage.semantic.emb[i : i + 1], k + 1)
        pairs = [(int(j), float(v)) for j, v in zip(idx[0], s[0], strict=True) if j >= 0 and j != i]
        return [self.item(j, score=v) for j, v in pairs[:k]]

    def search_ids(self, query: str, k: int = 10, mode: str = "vector", pool: int = 100) -> tuple:
        if mode != "bm25" and self.encoder is None:
            mode = "bm25"  # the encoder is an optional download
        rankings = []
        if mode in ("vector", "hybrid"):
            assert self.encoder is not None
            sims = self.b.stage.semantic.query_scores(self.encoder.query(query))[None]
            sims[:, self.unsearchable] = -np.inf
            items, val = top_k(sims, k if mode == "vector" else pool)
            if mode == "vector":
                return items[0], val[0]
            rankings.append(items[0])
        items, val = top_k(self.b.bm25.score(query)[None], k if mode == "bm25" else pool)
        ok = val[0] > 0
        if mode == "bm25":
            return items[0][ok], val[0][ok]
        rankings.append(items[0][ok])
        return fuse(rankings, k)

    def search(self, query: str, k: int = 10, mode: str = "vector") -> list[dict[str, Any]]:
        return [
            self.item(int(i), score=float(s)) for i, s in zip(*self.search_ids(query, k, mode), strict=True)
        ]


class FeedbackStore:
    """Click/purchase events, kept in SQLite until the next retraining."""

    def __init__(self, path: Path | None = None) -> None:
        path = path or ARTIFACTS / "feedback.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (ts INTEGER NOT NULL, user_id TEXT NOT NULL,"
            " item_id TEXT NOT NULL, event TEXT NOT NULL, model_version TEXT)"
        )

    def add(self, user_id: str, item_id: str, event: str, model_version: str) -> int:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                (int(time.time()), user_id, item_id, event, model_version),
            )
            return int(self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0])
