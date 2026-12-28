"""Train the LambdaRank re-ranker on validation-period labels, then choose the post-processing strength."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from recsys.config import ARTIFACTS, SEED
from recsys.data.split import EvalSet, Histories, cutoffs, eval_set
from recsys.evaluation.metrics import evaluate
from recsys.models.hybrid import FEATURES, SOURCES, CandidateStage, Ranker, parallel_map
from recsys.models.postprocess import Rules
from recsys.pipeline.common import (
    ablate,
    load_all,
    loggable,
    rank_lists,
    read_params,
    tracked,
    write_json,
)

NEGATIVES = 150  # sampled per user; all retrieved positives are kept
MAX_NDCG_LOSS = 0.01  # diversity may cost at most 1% of validation NDCG@10
SEMANTIC_COLS = np.array(
    [SOURCES.index("semantic"), len(SOURCES) + SOURCES.index("semantic"), FEATURES.index("max_sim_recent")]
)


def training_table(
    stage: CandidateStage, ev: EvalSet
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(user row, item, X, label); users without a retrieved positive are skipped."""
    targets = ev.targets.astype(bool).tocsr()

    def one(start: int, h: Histories):
        c = stage.candidates(h, stage.scores(h))
        y = np.asarray(targets[start + c.row, c.item]).ravel()
        rng = np.random.default_rng(SEED + start)
        order = np.lexsort((rng.random(len(y)), ~y, c.row))  # per user: positives first, then random
        first = np.searchsorted(c.row, np.arange(len(h) + 1))
        n_pos = np.bincount(c.row, weights=y, minlength=len(h)).astype(int)
        rank = np.arange(len(y)) - first[c.row]
        keep = order[(rank < n_pos[c.row] + NEGATIVES) & (n_pos[c.row] > 0)]
        keep.sort()
        return start + c.row[keep], c.item[keep], c.X[keep], y[keep], y.sum()

    parts = parallel_map(one, ev.hist)
    print(f"candidate recall on validation targets: {sum(p[4] for p in parts) / targets.nnz:.3f}")
    row, item, X, y = (np.concatenate([p[j] for p in parts]) for j in range(4))
    return row, item, X, y


def subset(ev: EvalSet, idx: np.ndarray) -> EvalSet:
    h = ev.hist
    lens = h.lengths[idx]
    ptr = np.concatenate([[0], np.cumsum(lens)])
    take = np.arange(ptr[-1]) - np.repeat(ptr[:-1] - h.indptr[idx], lens)
    hist = Histories(ptr, h.items[take], h.ts[take], h.positive[take], h.now[idx], h.n_items)
    return EvalSet(ev.users[idx], hist, ev.targets[idx], ev.segment[idx])


def main() -> None:
    log, items, emb = load_all()
    val, test, _ = cutoffs()
    past = log.before(val)
    params = read_params()
    stage = CandidateStage.fit(past, val, items, emb, params)
    ev = eval_set(log, val, test)
    row, _, X, y = training_table(stage, ev)
    held = np.random.default_rng(SEED).random(len(ev.users)) < 0.2  # users kept for early stopping and MMR
    tr, va = ~held[row], held[row]

    def groups(mask: np.ndarray) -> np.ndarray:
        g = np.bincount(row[mask], minlength=len(ev.users))
        return g[g > 0]

    out = ARTIFACTS / "ranker"
    out.mkdir(parents=True, exist_ok=True)
    print(f"ranker table: {X.shape}, {int(y.sum())} positives")
    ranker = Ranker.fit(X[tr], y[tr], groups(tr), X[va], y[va], groups(va))
    ranker.booster.save_model(str(out / "hybrid.txt"))

    X2, keep = ablate(X, SEMANTIC_COLS)
    tr2, va2 = tr & keep, va & keep
    Ranker.fit(X2[tr2], y[tr2], groups(tr2), X2[va2], y[va2], groups(va2)).booster.save_model(
        str(out / "no_semantic.txt")
    )

    # Post-processing strength, on held-out warm validation users only.
    hv = subset(ev, np.flatnonzero(held & (ev.segment == "warm")))
    n_users = len(np.unique(past.user))

    def score(rules: Rules | None) -> dict[str, float]:
        return evaluate(
            rank_lists(stage, ranker, hv.hist, 10, rules),
            hv.targets,
            stage.stats.count,
            n_users,
            stage.semantic.emb,
            ks=(10,),
        )

    base = score(None)
    curve = [{"mmr_lambda": 1.0, "category_cap": 1.0, "raw": True, **base}]
    best, best_div = Rules(mmr_lambda=1.0, category_cap=1.0), base["diversity@10"]
    for cap in (0.8, 0.6):
        for lam in (1.0, 0.95, 0.9, 0.8, 0.7):
            rules = Rules(mmr_lambda=lam, category_cap=cap)
            m = score(rules)
            curve.append({"mmr_lambda": lam, "category_cap": cap, "raw": False, **m})
            if m["ndcg@10"] >= (1 - MAX_NDCG_LOSS) * base["ndcg@10"] and m["diversity@10"] > best_div:
                best, best_div = rules, m["diversity@10"]
    write_json(out / "rules.json", asdict(best))
    write_json(
        out / "report.json",
        {
            "validation_raw": base,
            "mmr_curve": curve,
            "n_heldout_users": len(hv.users),
            "trees": ranker.booster.best_iteration,
            "importance": ranker.importance(),
        },
    )
    with tracked("ranker", {**asdict(best), "trees": ranker.booster.best_iteration}) as mlflow:
        mlflow.log_metrics(loggable(base))
        mlflow.log_artifact(str(out / "hybrid.txt"))
        mlflow.log_artifact(str(out / "report.json"))
    print("held-out validation, raw:", {k: round(v, 4) for k, v in base.items()})
    print("chosen rules:", best, "| top features:", list(ranker.importance().items())[:8])
