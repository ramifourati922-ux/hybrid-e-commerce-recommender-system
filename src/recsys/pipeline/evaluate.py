"""Score every model on the test period (or leave-last-out) with the shared metric function."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from recsys.config import ARTIFACTS, KS, REPORTS
from recsys.data.split import EvalSet, Histories, Interactions, cutoffs, eval_set, leave_last_out
from recsys.evaluation.metrics import bootstrap_diff, evaluate, per_user_accuracy
from recsys.models.generators import BPR, NEG, Popularity, mask_seen, top_k
from recsys.models.hybrid import SOURCES, Candidates, CandidateStage, Ranker, parallel_map
from recsys.models.postprocess import Rules
from recsys.pipeline.common import (
    load_all,
    loggable,
    rank_lists,
    ranked,
    read_params,
    recommend,
    tracked,
    write_json,
)
from recsys.pipeline.train_ranker import SEMANTIC_COLS, subset

HYBRID, FINAL = "Hybrid (re-ranker only)", "Hybrid + MMR + rules"
SINGLE = {
    "trending": "Popularity (recent)",
    "category": "Popularity (by category)",
    "knn": "Item-kNN",
    "als": "ALS",
    "semantic": "Semantic (e5)",
}
ORDER = (
    "Popularity (global)",
    "Popularity (recent)",
    "Popularity (by category)",
    "Item-kNN",
    "ALS",
    "BPR",
    "Semantic (e5)",
    "Rank fusion (RRF)",
    "Hybrid without semantic",
    HYBRID,
    FINAL,
)


def load_rules() -> Rules:
    return Rules(**json.loads((ARTIFACTS / "ranker" / "rules.json").read_text()))


def rrf(c: Candidates, k: int) -> np.ndarray:
    """Naive hybrid: reciprocal-rank fusion of the generators. What the learned ranker has to beat."""
    rr = c.X[:, len(SOURCES) : 2 * len(SOURCES)]
    rank = np.divide(1.0, rr, out=np.full_like(rr, np.inf), where=rr > 0)
    s = (1.0 / (60.0 + rank)).sum(1)
    order = np.lexsort((-s, c.row))
    pos = np.arange(len(order)) - np.searchsorted(c.row, np.arange(c.n_users))[c.row]
    out = np.full((c.n_users, k), -1)
    top = pos < k
    out[c.row[top], pos[top]] = c.item[order][top]
    return out


def run_models(
    past: Interactions, now: int, ev: EvalSet, items: pd.DataFrame, emb: np.ndarray, k: int = 20
) -> tuple[CandidateStage, dict[str, np.ndarray]]:
    """Every model on the same users. Generator scores are computed once and shared."""
    params = read_params()
    stage = CandidateStage.fit(past, now, items, emb, params)
    pop = Popularity(past, now)
    bpr = BPR.fit(past.k_core(5), pop, **params["bpr"])
    ranker = Ranker.load(str(ARTIFACTS / "ranker" / "hybrid.txt"))
    ablated = Ranker.load(str(ARTIFACTS / "ranker" / "no_semantic.txt"))
    repeatable, rules = stage.stats.consumable, load_rules()

    def one(start: int, h: Histories) -> dict[str, np.ndarray]:
        scores = stage.scores(h)
        extra = {
            "Popularity (global)": pop.score(h),
            "BPR": bpr.score_users(ev.users[start : start + len(h)], h),
        }
        top = {n: top_k(mask_seen(s, h, repeatable), k)[0] for n, s in extra.items()}
        top |= {n: top_k(scores[g], k)[0] for g, n in SINGLE.items()}
        cand = stage.candidates(h, scores)
        top["Rank fusion (RRF)"] = rrf(cand, k)
        top["Hybrid without semantic"] = ranked(stage, cand, ablated, k, [None], SEMANTIC_COLS)[0]
        top[HYBRID], top[FINAL] = ranked(stage, cand, ranker, k, [None, rules])
        return top

    t = time.time()
    parts = parallel_map(one, ev.hist)
    print(f"  recommended for {len(ev.users)} users in {time.time() - t:.0f}s", flush=True)
    return stage, {n: np.concatenate([p[n] for p in parts]) for n in ORDER}


def cold_items(stage: CandidateStage, recs: dict[str, np.ndarray], ev: EvalSet) -> dict:
    """End-to-end recall on never-seen items, and ranking quality inside the never-seen pool."""
    is_new = stage.stats.count == 0
    t = ev.targets.tocsc()[:, np.flatnonzero(is_new)].tocsr()
    has = np.diff(t.indptr) > 0
    known_user = ev.segment != "new"  # nothing can be matched to a new item without any history
    rows = np.flatnonzero(has & known_user)
    cold_t = ev.targets[rows].multiply(is_new[None].astype(np.float32)).tocsr()
    cold_t.eliminate_zeros()
    out: dict = {
        "n_new_items": int(is_new.sum()),
        "n_users": len(rows),
        "share_of_all_targets": float(t.nnz / ev.targets.nnz),
    }
    # New items are in the catalogue only because someone bought them later, so a model that favours them
    # blindly would profit from how the dataset was built. This share shows whether that happens.
    out["share_of_slots_to_new_items"] = {
        n: float(is_new[r[:, :10][r[:, :10] >= 0]].mean()) for n, r in recs.items()
    }
    out["end_to_end"] = {
        name: {f"recall@{k}": float(per_user_accuracy(r[rows], cold_t, k)["recall"].mean()) for k in KS}
        for name, r in recs.items()
    }
    sub = subset(ev, rows)

    def sem(_: int, h: Histories) -> np.ndarray:
        s = stage.semantic.score(h)
        s[:, ~is_new] = NEG
        return s

    ranker = Ranker.load(str(ARTIFACTS / "ranker" / "hybrid.txt"))
    pool = {
        "Semantic (e5)": recommend(sem, sub.hist, 20, stage.stats.consumable),
        HYBRID: rank_lists(stage, ranker, sub.hist, 20, [None], allowed=is_new)[0],
    }
    out["within_pool"] = {
        n: {
            m: float(v.mean())
            for k in KS
            for m, v in ((f"{a}@{k}", b) for a, b in per_user_accuracy(r, cold_t, k).items())
        }
        for n, r in pool.items()
    }
    out["within_pool"]["Random (expected)"] = {f"recall@{k}": k / int(is_new.sum()) for k in KS}
    return out


def summarise(stage, recs, ev: EvalSet, n_users: int) -> dict:
    res: dict = {}
    for seg in ("warm", "cold", "new"):
        m = ev.segment == seg
        if m.any():
            res[seg] = {
                n: evaluate(r[m], ev.targets[m], stage.stats.count, n_users, stage.semantic.emb, KS)
                for n, r in recs.items()
            }
    return res


def show(res: dict) -> None:
    cols = (
        "recall@10",
        "ndcg@10",
        "map@10",
        "hitrate@10",
        "mrr@10",
        "recall@20",
        "ndcg@20",
        "coverage@10",
        "diversity@10",
        "novelty@10",
        "head_share@10",
    )
    for seg, table in res.items():
        print(f"\n== {seg} ({next(iter(table.values()))['n_users']:.0f} users)")
        print(
            " " * 28
            + "".join(f"{c.replace('coverage', 'cov').replace('diversity', 'div')[:12]:>13}" for c in cols)
        )
        for name, m in table.items():
            print(f"{name:<28}" + "".join(f"{m[c]:13.4f}" for c in cols))


def main(protocol: str = "temporal") -> None:
    log, items, emb = load_all()
    _, test, end = cutoffs()
    if protocol == "temporal":
        past, now = log.before(test), test
        ev = eval_set(log, test, end)
    else:
        past, ev = leave_last_out(log)
        now = end
    stage, recs = run_models(past, now, ev, items, emb)
    res = summarise(stage, recs, ev, len(np.unique(past.user)))
    show(res)
    report: dict = {"protocol": protocol, "segments": res}
    if protocol == "temporal":
        report["cold_items"] = cold_items(stage, recs, ev)
        report["significance"] = {}
        for seg in ("warm", "cold", "new"):
            m = ev.segment == seg
            per = {n: per_user_accuracy(r[m], ev.targets[m], 10)["ndcg"] for n, r in recs.items()}
            singles = [n for n in per if not n.startswith(("Hybrid", "Rank"))]
            best = max(singles, key=lambda n: per[n].mean())
            report["significance"][seg] = {
                f"{a} vs {b}": dict(zip(("diff", "lo", "hi"), bootstrap_diff(per[a], per[b]), strict=True))
                for a, b in (
                    (HYBRID, best),
                    (FINAL, best),
                    (HYBRID, "Rank fusion (RRF)"),
                    (HYBRID, "Hybrid without semantic"),
                )
            }
        print(json.dumps({k: report[k] for k in ("cold_items", "significance")}, indent=1))
    write_json(REPORTS / f"results_{protocol}.json", report)
    for name in recs:
        with tracked(f"{protocol}: {name}") as mlflow:
            for seg, table in res.items():
                mlflow.log_metrics({f"{seg}_{k}": v for k, v in loggable(table[name]).items()})
