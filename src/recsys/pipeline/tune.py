"""Hyper-parameter search on the validation period: seeded, fixed budget, same budget logic for all."""

from __future__ import annotations

import time

import numpy as np

from recsys.config import SEED
from recsys.data.split import cutoffs, eval_set
from recsys.models.generators import ALS, BPR, Generator, ItemKNN, Popularity, Semantic
from recsys.pipeline.common import PARAMS, load_all, ndcg10, recommend, tracked, write_json

TRIALS = {"als": 20, "bpr": 20, "knn": 20, "semantic": 6}
N_USERS = 3000  # warm validation users used to compare trials


def space(trial, model: str) -> dict:
    if model == "als":
        return {
            "factors": trial.suggest_categorical("factors", [16, 32, 64, 128]),
            "reg": trial.suggest_float("reg", 1e-2, 50, log=True),
            "alpha": trial.suggest_float("alpha", 1.5, 60, log=True),
            "iterations": trial.suggest_int("iterations", 5, 20),
        }
    if model == "bpr":
        return {
            "factors": trial.suggest_categorical("factors", [16, 32, 64, 128]),
            "reg": trial.suggest_float("reg", 1e-4, 1e-1, log=True),
            "lr": trial.suggest_float("lr", 5e-3, 0.2, log=True),
            "iterations": trial.suggest_int("iterations", 20, 150),
        }
    if model == "knn":
        return {
            "n_neighbours": trial.suggest_categorical("n_neighbours", [10, 25, 50, 100, 200]),
            "shrink": trial.suggest_float("shrink", 0.5, 100, log=True),
            "half_life_days": trial.suggest_float("half_life_days", 15, 2000, log=True),
        }
    return {"half_life_days": trial.suggest_categorical("half_life_days", [7, 30, 90, 180, 365, 1500])}


def main(model: str) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log, items, emb = load_all(with_emb=model == "semantic")
    val, test, _ = cutoffs()
    past = log.before(val)
    ev = eval_set(log, val, test, max_per_segment=N_USERS)
    warm = np.flatnonzero(ev.segment == "warm")
    ev.hist, ev.targets, ev.users = (
        ev.hist.slice(0, len(warm)),
        ev.targets[: len(warm)],
        ev.users[: len(warm)],
    )
    ui = past.k_core(5)
    consumable = items.consumable.to_numpy(dtype=bool)
    fallback = Popularity(past, val)

    def objective(trial) -> float:
        p = space(trial, model)
        if model == "bpr":
            bpr = BPR.fit(ui, fallback, **p)
            fn = lambda s, h: bpr.score_users(ev.users[s : s + len(h)], h)  # noqa: E731
        else:
            gen: Generator
            if model == "als":
                gen = ALS.fit(ui, **p)
            elif model == "knn":
                gen = ItemKNN.fit(ui, **p)
            else:
                gen = Semantic(emb, **p)
            fn = lambda s, h: gen.score(h)  # noqa: E731
        return ndcg10(recommend(fn, ev.hist, 10, consumable), ev)

    sampler = (
        optuna.samplers.GridSampler({"half_life_days": [7, 30, 90, 180, 365, 1500]}, seed=SEED)
        if model == "semantic"
        else optuna.samplers.TPESampler(seed=SEED)
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    t = time.time()
    study.optimize(objective, n_trials=TRIALS[model])
    write_json(
        PARAMS / f"{model}.json",
        {
            "params": study.best_params,
            "val_ndcg@10": study.best_value,
            "seconds": time.time() - t,
            "trials": [{**x.params, "ndcg": x.value} for x in study.trials],
        },
    )
    with tracked(f"tune-{model}", study.best_params) as mlflow:
        mlflow.log_metric("val_ndcg_at_10", study.best_value)
        for x in study.trials:
            mlflow.log_metric("trial_ndcg", x.value or 0.0, step=x.number)
    print(f"{model}: {study.best_value:.4f} {study.best_params} ({time.time() - t:.0f}s)")
