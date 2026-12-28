"""Train the LambdaRank re-ranker on rolling past cutoffs, then choose the post-processing strength.

Item features (age, popularity, trend) are constant within one cutoff, so a ranker trained on a single
cutoff can memorise individual products through them, and early stopping on other users of the *same*
cutoff cannot notice. Several cutoffs, checked on a later one, force it to learn what carries over in time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from recsys.config import ARTIFACTS, DAY, REPORTS, SEED
from recsys.data.prepare import epoch
from recsys.data.split import SEGMENTS, EvalSet, Histories, cutoffs, eval_set
from recsys.evaluation.metrics import evaluate, per_user_accuracy
from recsys.models.generators import top_k
from recsys.models.hybrid import FEATURES, SOURCES, CandidateStage, Ranker, parallel_map
from recsys.models.postprocess import Rules
from recsys.pipeline.common import (
    ablate,
    load_all,
    rank_lists,
    ranked,
    read_params,
    tracked,
    write_json,
)

SNAPSHOTS = ("2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01", "2022-02-01")
HORIZON_DAYS = 150  # label window, as long as the validation and test windows
USERS_PER_SEGMENT = 2500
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


@dataclass
class Table:
    """Training rows of one snapshot; `row` is the user's position in the snapshot's evaluation set."""

    row: np.ndarray
    X: np.ndarray
    y: np.ndarray

    def select(self, keep: np.ndarray) -> Table:
        return Table(self.row[keep], self.X[keep], self.y[keep])

    @property
    def groups(self) -> np.ndarray:
        g = np.bincount(self.row)
        return g[g > 0]


def stack(tables: list[Table]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([t.X for t in tables]),
        np.concatenate([t.y for t in tables]),
        np.concatenate([t.groups for t in tables]),
    )


def fit(train: list[Table], stop: Table, params: dict | None = None) -> Ranker:
    return Ranker.fit(*stack(train), *stack([stop]), params)


def main() -> None:
    log, items, emb = load_all()
    val, test, _ = cutoffs()
    params = read_params()

    tables = []
    for date in SNAPSHOTS:
        cut = epoch(date)
        end = cut + HORIZON_DAYS * DAY
        assert end <= val + DAY, "ranker labels must end before the validation period"
        stage = CandidateStage.fit(log.before(cut), cut, items, emb, params)
        row, _, X, y = training_table(stage, eval_set(log, cut, min(end, val), USERS_PER_SEGMENT))
        tables.append(Table(row, X, y))
        print(f"snapshot {date}: {len(y)} rows, {int(y.sum())} positives", flush=True)

    past = log.before(val)
    stage = CandidateStage.fit(past, val, items, emb, params)
    ev = eval_set(log, val, test, 2 * USERS_PER_SEGMENT)
    row, _, X, y = training_table(stage, ev)
    vt = Table(row, X, y)
    held = np.random.default_rng(SEED).random(len(ev.users)) < 0.5  # one half stops, the other compares
    stop = vt.select(~held[vt.row])

    # Which training design survives the move to the next period? Decided on validation only.
    free = {"monotone_constraints": [0] * len(FEATURES)}
    designs = {
        "one snapshot": fit(tables[-1:], stop, free),
        "rolling snapshots": fit(tables, stop, free),
        "rolling snapshots + monotone": fit(tables, stop),
    }
    hv = subset(ev, np.flatnonzero(held))
    singles = {"trending": "Popularity (recent)", "knn": "Item-kNN", "als": "ALS"}

    def one(_: int, h: Histories) -> dict[str, np.ndarray]:
        scores = stage.scores(h)
        cand = stage.candidates(h, scores)
        out = {n: ranked(stage, cand, r, 10, [None])[0] for n, r in designs.items()}
        return out | {n: top_k(scores[g], 10)[0] for g, n in singles.items()}

    parts = parallel_map(one, hv.hist)
    comparison: dict[str, dict[str, float]] = {}
    for name in parts[0]:
        nd = per_user_accuracy(np.concatenate([p[name] for p in parts]), hv.targets, 10)["ndcg"]
        comparison[name] = {seg: float(nd[hv.segment == seg].mean()) for seg in SEGMENTS}
        comparison[name]["mean"] = float(np.mean([comparison[name][s] for s in SEGMENTS]))
        print(f"{name:<30}" + "  ".join(f"{s} {v:.4f}" for s, v in comparison[name].items()), flush=True)
    chosen = max(designs, key=lambda n: comparison[n]["mean"])
    print("chosen design:", chosen)

    # Final ranker: same design and tree count, with the validation snapshot added as the most recent one.
    trees = designs[chosen].booster.best_iteration
    p = {"monotone_constraints": free["monotone_constraints"]} if "monotone" not in chosen else {}
    used = tables[-1:] if chosen == "one snapshot" else tables
    ranker = Ranker.fit(*stack([*used, vt]), params=p, rounds=trees)
    out = ARTIFACTS / "ranker"
    out.mkdir(parents=True, exist_ok=True)
    ranker.booster.save_model(str(out / "hybrid.txt"))

    cut_tables = []
    for t in [*used, vt]:
        X2, keep = ablate(t.X, SEMANTIC_COLS)
        cut_tables.append(Table(t.row, X2, t.y).select(keep))
    Ranker.fit(*stack(cut_tables), params=p, rounds=trees).booster.save_model(str(out / "no_semantic.txt"))

    # Post-processing strength: held-out warm validation users, with the ranker that never saw them.
    hw = subset(hv, np.flatnonzero(hv.segment == "warm"))
    n_users = len(np.unique(past.user))
    grid = [Rules(mmr_lambda=x, category_cap=cap) for cap in (0.8, 0.6) for x in (1.0, 0.95, 0.9, 0.8, 0.7)]
    lists = rank_lists(stage, designs[chosen], hw.hist, 10, [None, *grid])
    scored = [
        evaluate(r, hw.targets, stage.stats.count, n_users, stage.semantic.emb, ks=(10,)) for r in lists
    ]
    base = scored[0]
    curve: list[dict] = [{"mmr_lambda": 1.0, "category_cap": 1.0, "raw": True, **base}]
    best, best_div = Rules(mmr_lambda=1.0, category_cap=1.0), base["diversity@10"]
    for rules, m in zip(grid, scored[1:], strict=True):
        curve.append({"mmr_lambda": rules.mmr_lambda, "category_cap": rules.category_cap, "raw": False, **m})
        if m["ndcg@10"] >= (1 - MAX_NDCG_LOSS) * base["ndcg@10"] and m["diversity@10"] > best_div:
            best, best_div = rules, m["diversity@10"]
    write_json(out / "rules.json", asdict(best))
    report = {
        "designs_validation_ndcg@10": comparison,
        "chosen": chosen,
        "trees": trees,
        "mmr_curve": curve,
        "n_heldout_users": len(hw.users),
        "importance": ranker.importance(),
    }
    write_json(REPORTS / "ranker.json", report)
    with tracked("ranker", {**asdict(best), "trees": trees, "design": chosen}) as mlflow:
        mlflow.log_metrics({f"val_ndcg_{s}": v for s, v in comparison[chosen].items()})
        mlflow.log_artifact(str(out / "hybrid.txt"))
        mlflow.log_artifact(str(REPORTS / "ranker.json"))
    print("chosen rules:", best, "| top features:", list(ranker.importance().items())[:8])
