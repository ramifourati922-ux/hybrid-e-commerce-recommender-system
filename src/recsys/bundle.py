"""The versioned model bundle: everything serving needs, in plain numpy/parquet/LightGBM files."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import ARTIFACTS
from recsys.data.split import Histories
from recsys.models.generators import ALS, ItemKNN, Semantic
from recsys.models.hybrid import CandidateStage, ItemStats, Ranker
from recsys.models.postprocess import Rules
from recsys.search import BM25

MODELS = ARTIFACTS / "models"


def latest() -> Path:
    return MODELS / (MODELS / "LATEST").read_text().strip()


@dataclass
class Bundle:
    version: str
    cutoff: int
    stage: CandidateStage
    ranker: Ranker
    rules: Rules
    items: pd.DataFrame
    bm25: BM25
    user_ids: np.ndarray  # sorted
    hist: Histories  # one row per user_ids
    future: sp.csr_matrix  # what test users went on to buy, for the demo only (user_ids x items)
    popularity: np.ndarray

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        st, s = self.stage.stats, self.stage
        np.savez_compressed(
            path / "arrays.npz",
            als_y=s.als.y,
            als_gram=s.als.gram,
            count=st.count,
            trend=st.trend,
            age_days=st.age_days,
            mean_rating=st.mean_rating,
            price=st.price,
            cat=st.cat,
            consumable=st.consumable,
            emb_mean=s.semantic.mean,
            popularity=self.popularity,
            user_ids=self.user_ids.astype("S"),
            h_indptr=self.hist.indptr,
            h_items=self.hist.items,
            h_ts=self.hist.ts,
            h_pos=self.hist.positive,
        )
        np.save(path / "emb.npy", s.semantic.emb.astype(np.float16))
        sp.save_npz(path / "knn.npz", s.knn.sim)
        sp.save_npz(path / "future.npz", self.future)
        sp.save_npz(path / "bm25.npz", self.bm25.weights)
        (path / "vocab.json").write_text(json.dumps(self.bm25.vocab, ensure_ascii=False), encoding="utf-8")
        self.items.to_parquet(path / "items.parquet")
        self.ranker.booster.save_model(str(path / "ranker.txt"))
        (path / "config.json").write_text(
            json.dumps(
                {
                    "version": self.version,
                    "cutoff": self.cutoff,
                    "rules": asdict(self.rules),
                    "als": {"alpha": s.als.alpha, "reg": s.als.reg},
                    "knn_half_life": s.knn.half_life,
                    "semantic_half_life": s.semantic.half_life,
                    "cat_names": st.cat_names,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> Bundle:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        a = np.load(path / "arrays.npz")
        stats = ItemStats(
            a["count"],
            a["trend"],
            a["age_days"],
            a["mean_rating"],
            a["price"],
            a["cat"],
            cfg["cat_names"],
            a["consumable"],
        )
        stage = CandidateStage(
            ALS(a["als_y"], cfg["als"]["alpha"], cfg["als"]["reg"], a["als_gram"]),
            ItemKNN(sp.load_npz(path / "knn.npz"), cfg["knn_half_life"]),
            Semantic(np.load(path / "emb.npy"), cfg["semantic_half_life"], a["emb_mean"]),
            stats,
        )
        users = a["user_ids"].astype("U")
        now = np.full(len(users), cfg["cutoff"], dtype=np.int64)
        hist = Histories(a["h_indptr"], a["h_items"], a["h_ts"], a["h_pos"], now, len(stats.count))
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        return cls(
            cfg["version"],
            cfg["cutoff"],
            stage,
            Ranker.load(str(path / "ranker.txt")),
            Rules(**cfg["rules"]),
            pd.read_parquet(path / "items.parquet"),
            BM25(sp.load_npz(path / "bm25.npz").tocsc(), vocab),
            users,
            hist,
            sp.load_npz(path / "future.npz").tocsr(),
            a["popularity"],
        )

    def subset(self, users: np.ndarray, keep_items: np.ndarray, version: str, names: list[str]) -> Bundle:
        """A small self-consistent copy for the public demo; user ids are replaced by `names`."""
        keep = np.sort(keep_items)
        new_of = np.full(len(self.items), -1)
        new_of[keep] = np.arange(len(keep))
        st, s = self.stage.stats, self.stage
        stats = ItemStats(
            st.count[keep],
            st.trend[keep],
            st.age_days[keep],
            st.mean_rating[keep],
            st.price[keep],
            st.cat[keep],
            st.cat_names,
            st.consumable[keep],
        )
        stage = CandidateStage(
            ALS(s.als.y[keep], s.als.alpha, s.als.reg, s.als.gram),
            ItemKNN(s.knn.sim[keep][:, keep].tocsr(), s.knn.half_life),
            Semantic(s.semantic.emb[keep], s.semantic.half_life, s.semantic.mean),
            stats,
        )
        rows = [self.hist.slice(u, u + 1) for u in users]
        hist = Histories(
            np.concatenate([[0], np.cumsum([len(h.items) for h in rows])]).astype(np.int64),
            new_of[np.concatenate([h.items for h in rows])].astype(np.int32),
            np.concatenate([h.ts for h in rows]),
            np.concatenate([h.positive for h in rows]),
            np.full(len(users), self.cutoff, dtype=np.int64),
            len(keep),
        )
        if (hist.items < 0).any():
            raise ValueError("keep_items must contain every history item of the kept users")
        items = self.items.iloc[keep].reset_index(drop=True)
        bm = self.bm25.weights.tocsr()[keep].tocsc()
        used = np.flatnonzero(np.diff(bm.indptr))
        new_col = {int(c): j for j, c in enumerate(used)}
        vocab = {t: new_col[c] for t, c in self.bm25.vocab.items() if c in new_col}
        return Bundle(
            version,
            self.cutoff,
            stage,
            self.ranker,
            self.rules,
            items,
            BM25(bm[:, used], vocab),
            np.array(names),
            hist,
            self.future[users][:, keep].tocsr(),
            self.popularity[keep],
        )
