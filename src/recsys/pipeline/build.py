"""Freeze the final model into a versioned bundle, and cut the small public demo from it."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.bundle import MODELS, Bundle, latest
from recsys.config import ARTIFACTS, DATA_CFG, PROCESSED, ROOT, SEED
from recsys.data.prepare import item_text
from recsys.data.split import Interactions, cutoffs
from recsys.models.generators import Popularity
from recsys.models.hybrid import CandidateStage, Ranker
from recsys.models.postprocess import Rules
from recsys.pipeline.common import load_all, read_params, tracked
from recsys.search import BM25


def make_bundle(
    log: Interactions,
    items: pd.DataFrame,
    emb: np.ndarray,
    user_ids: np.ndarray,
    cutoff: int,
    end: int,
    params: dict,
    ranker: Ranker,
    rules: Rules,
    version: str,
    k_core: int = 5,
) -> Bundle:
    past = log.before(cutoff)
    stage = CandidateStage.fit(past, cutoff, items, emb, params, k_core)
    known = np.unique(past.user)
    row = np.full(log.n_users, -1)
    row[known] = np.arange(len(known))
    m = (log.ts >= cutoff) & (log.ts < end) & log.positive & (row[log.user] >= 0)
    future = sp.csr_matrix(
        (np.ones(m.sum(), dtype=np.float32), (row[log.user[m]], log.item[m])), shape=(len(known), log.n_items)
    )
    return Bundle(
        version,
        cutoff,
        stage,
        ranker,
        rules,
        items,
        BM25.fit(item_text(items)),
        user_ids[known],
        past.histories(known, cutoff),
        future,
        Popularity(past, cutoff).scores,
    )


def main() -> None:
    log, items, emb = load_all()
    _, test, end = cutoffs()
    params = read_params()
    rules = Rules(**json.loads((ARTIFACTS / "ranker" / "rules.json").read_text()))
    ranker_file = ARTIFACTS / "ranker" / "hybrid.txt"
    digest = hashlib.sha256(
        ranker_file.read_bytes()
        + json.dumps(params, sort_keys=True).encode()
        + (PROCESSED / "embeddings.key").read_bytes()
    ).hexdigest()[:8]
    version = f"{DATA_CFG.test_start.replace('-', '')}-{digest}"  # training cutoff + content hash
    user_ids = pd.read_parquet(PROCESSED / "users.parquet").user_id.to_numpy()
    b = make_bundle(
        log, items, emb, user_ids, test, end, params, Ranker.load(str(ranker_file)), rules, version
    )
    b.save(MODELS / version)
    (MODELS / "LATEST").write_text(version)
    size = sum(f.stat().st_size for f in (MODELS / version).iterdir()) / 1e6
    with tracked(f"bundle {version}", {"version": version, "users": len(b.user_ids)}) as mlflow:
        mlflow.log_metric("size_mb", size)
        mlflow.log_artifact(str(MODELS / version / "config.json"))
    print(f"bundle {version}: {size:.0f} MB, {len(b.user_ids)} users, {len(items)} items")


def demo(n_users: int = 150, n_items: int = 6000, out: Path | None = None) -> None:
    """Random warm test users (not cherry-picked), their items, and the most popular rest of the catalogue."""
    b = Bundle.load(latest())
    n_hist, n_future = b.hist.lengths, np.diff(b.future.indptr)
    pool = np.flatnonzero((n_hist >= 5) & (n_hist <= 40) & (n_future > 0))
    users = np.sort(np.random.default_rng(SEED).choice(pool, min(n_users, len(pool)), replace=False))
    must = np.unique(
        np.concatenate([b.hist.slice(u, u + 1).items for u in users] + [b.future[users].indices])
    )
    new = np.flatnonzero(b.stage.stats.count == 0)[:300]
    must = np.union1d(must, new)
    rest = np.setdiff1d(
        np.argsort(-(b.stage.stats.count + 20 * b.stage.stats.trend)), must, assume_unique=True
    )
    order = np.argsort(-(b.stage.stats.count + 20 * b.stage.stats.trend)[rest])
    keep = np.union1d(must, rest[order[: max(0, n_items - len(must))]])
    out = out or ARTIFACTS / "demo"
    small = b.subset(users, keep, f"{b.version}-demo", [f"demo-{i + 1:03d}" for i in range(len(users))])
    small.save(out)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"demo bundle: {len(users)} users, {len(keep)} items, {size:.1f} MB -> {out}")


def space() -> None:
    """Assemble the folder to upload to Hugging Face Spaces. Nothing is uploaded here."""
    out = ARTIFACTS / "space"
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("src", "app", "reports"):
        shutil.copytree(ROOT / name, out / name, dirs_exist_ok=True, ignore=ignore)
    shutil.copytree(ARTIFACTS / "demo", out / "artifacts" / "demo", dirs_exist_ok=True)
    for f in ("README.md", "Dockerfile"):
        shutil.copy(ROOT / "deploy" / "spaces" / f, out / f)
    export = [
        "uv",
        "export",
        "--frozen",
        "--no-default-groups",
        "--group",
        "app",
        "--no-emit-project",
        "--no-hashes",
        "-o",
        str(out / "requirements.txt"),
    ]
    subprocess.run(export, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
    files = [f for f in out.rglob("*") if f.is_file()]
    print(
        f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, largest "
        f"{max(f.stat().st_size for f in files) / 1e6:.1f} MB -> {out}"
    )
