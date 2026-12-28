"""Shared helpers of the offline stages."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys.config import ARTIFACTS, PROCESSED, ROOT
from recsys.data.split import EvalSet, Histories, Interactions
from recsys.evaluation.metrics import per_user_accuracy
from recsys.models.generators import mask_seen, top_k
from recsys.models.hybrid import Candidates, CandidateStage, Ranker, final_scores, parallel_map
from recsys.models.postprocess import Rules, select

PARAMS = ARTIFACTS / "params"


def load_all(with_emb: bool = True) -> tuple[Interactions, pd.DataFrame, np.ndarray]:
    items = pd.read_parquet(PROCESSED / "items.parquet")
    emb = np.load(PROCESSED / "embeddings.npy").astype(np.float32) if with_emb else np.empty((0, 0))
    return Interactions.load(), items, emb


def read_params() -> dict[str, Any]:
    return {f.stem: json.loads(f.read_text())["params"] for f in PARAMS.glob("*.json")}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def recommend(
    score: Callable[[int, Histories], np.ndarray],
    hist: Histories,
    k: int,
    consumable: np.ndarray,
    workers: int = 4,
) -> np.ndarray:
    """Top-k of a single generator with the same already-bought rule as every other model."""

    def one(start: int, h: Histories) -> np.ndarray:
        return top_k(mask_seen(score(start, h), h, consumable), k)[0]

    return np.concatenate(parallel_map(one, hist, workers))


def ndcg10(recs: np.ndarray, ev: EvalSet) -> float:
    return float(per_user_accuracy(recs, ev.targets, 10)["ndcg"].mean())


def ranked(
    stage: CandidateStage,
    cand: Candidates,
    ranker: Ranker,
    k: int,
    rules: Sequence[Rules | None],
    columns: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Re-rank one batch of candidates; one top-k array per entry of `rules` (None = no post-processing)."""
    keep = np.ones(len(cand.row), dtype=bool)
    X = cand.X
    if columns is not None:
        X, keep = ablate(X, columns)
    row, item = cand.row[keep], cand.item[keep]
    s = final_scores(ranker, X[keep])
    bounds = np.searchsorted(row, np.arange(cand.n_users + 1))
    is_new = stage.stats.count == 0
    out = [np.full((cand.n_users, k), -1) for _ in rules]
    for u in range(cand.n_users):
        a, b = bounds[u], bounds[u + 1]
        if a == b:
            continue
        for o, r in zip(out, rules, strict=True):
            if r is None:
                pos = np.argsort(-s[a:b], kind="stable")[:k]
            else:
                pos = select(
                    item[a:b],
                    s[a:b],
                    stage.semantic.emb,
                    stage.stats.cat,
                    k,
                    r,
                    is_new=is_new,
                )
            o[u, : len(pos)] = item[a:b][pos]
    return out


def rank_lists(
    stage: CandidateStage,
    ranker: Ranker,
    hist: Histories,
    k: int,
    rules: Sequence[Rules | None],
    allowed: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Two-stage recommendation for many users, once per entry of `rules`; candidates are computed once."""

    def one(_: int, h: Histories) -> list[np.ndarray]:
        return ranked(stage, stage.candidates(h, stage.scores(h, allowed)), ranker, k, rules)

    parts = parallel_map(one, hist)
    return [np.concatenate([p[j] for p in parts]) for j in range(len(rules))]


def ablate(X: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove feature columns, and the candidates that only the removed generators had retrieved."""
    X = X.copy()
    X[:, columns] = 0
    X[:, 10] = (X[:, 5:10] > 0).sum(1)
    return X, X[:, 10] > 0


@contextmanager
def tracked(run_name: str, params: dict | None = None):
    """Local MLflow run (SQLite file in the project)."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("hybrid-recsys") is None:
        mlflow.create_experiment("hybrid-recsys", artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment("hybrid-recsys")
    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params(params)
        yield mlflow


def loggable(metrics: dict[str, float]) -> dict[str, float]:
    return {k.replace("@", "_at_"): float(v) for k, v in metrics.items() if np.isfinite(v)}
