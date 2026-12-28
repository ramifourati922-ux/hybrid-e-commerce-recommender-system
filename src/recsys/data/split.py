"""Temporal splits, user histories and evaluation sets. The only place that decides what is 'past'."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import DATA_CFG, DAY, PROCESSED, SEED
from recsys.data.prepare import epoch

SEGMENTS = ("warm", "cold", "new")


@dataclass
class Histories:
    """Past interactions of a batch of users, in CSR layout, each row ordered by time."""

    indptr: np.ndarray
    items: np.ndarray
    ts: np.ndarray
    positive: np.ndarray
    now: np.ndarray  # per user: the moment the recommendation is made
    n_items: int

    def __len__(self) -> int:
        return len(self.indptr) - 1

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.indptr)

    @property
    def rows(self) -> np.ndarray:
        return np.repeat(np.arange(len(self)), self.lengths)

    def seen(self) -> sp.csr_matrix:
        data = np.ones(len(self.items), dtype=np.float32)
        return sp.csr_matrix((data, self.items, self.indptr), shape=(len(self), self.n_items))

    def weights(self, half_life_days: float | None = None) -> sp.csr_matrix:
        """Positives only, optionally decayed by age."""
        w = self.positive.astype(np.float32)
        if half_life_days:
            age = np.maximum(self.now[self.rows] - self.ts, 0) / DAY
            w = w * np.exp2(-age / half_life_days).astype(np.float32)
        m = sp.csr_matrix((w, self.items.copy(), self.indptr.copy()), shape=(len(self), self.n_items))
        m.eliminate_zeros()
        return m

    def slice(self, start: int, stop: int) -> Histories:
        a, b = self.indptr[start], self.indptr[stop]
        return Histories(
            self.indptr[start : stop + 1] - a,
            self.items[a:b],
            self.ts[a:b],
            self.positive[a:b],
            self.now[start:stop],
            self.n_items,
        )

    @classmethod
    def from_lists(cls, lists: list[list[int]], now: float, n_items: int) -> Histories:
        """Anonymous sessions: every item counts as a positive that happened just now."""
        flat = np.array([i for row in lists for i in row], dtype=np.int32)
        ptr = np.concatenate([[0], np.cumsum([len(row) for row in lists])]).astype(np.int64)
        return cls(
            ptr,
            flat,
            np.full(len(flat), now, dtype=np.int64),
            np.ones(len(flat), dtype=bool),
            np.full(len(lists), now, dtype=np.int64),
            n_items,
        )


@dataclass
class EvalSet:
    users: np.ndarray
    hist: Histories
    targets: sp.csr_matrix
    segment: np.ndarray  # one of SEGMENTS per user


class Interactions:
    """The full log. `before(t)` is the only way models get training data."""

    def __init__(self, df: pd.DataFrame, n_users: int, n_items: int) -> None:
        self.user = df.user.to_numpy()
        self.item = df.item.to_numpy()
        self.ts = df.ts.to_numpy()
        self.positive = (df.rating >= DATA_CFG.min_rating).to_numpy()
        self.rating = df.rating.to_numpy()
        self.n_users, self.n_items = n_users, n_items

    @classmethod
    def load(cls) -> Interactions:
        df = pd.read_parquet(PROCESSED / "interactions.parquet")
        n_items = len(pd.read_parquet(PROCESSED / "items.parquet", columns=["item_id"]))
        return cls(df, int(df.user.max()) + 1, n_items)

    def select(self, mask: np.ndarray) -> Interactions:
        new = object.__new__(Interactions)
        for name in ("user", "item", "ts", "positive", "rating"):
            setattr(new, name, getattr(self, name)[mask])
        new.n_users, new.n_items = self.n_users, self.n_items
        return new

    def before(self, cutoff: int) -> Interactions:
        return self.select(self.ts < cutoff)

    def histories(self, users: np.ndarray, now: int | np.ndarray) -> Histories:
        """Histories from this (already truncated) log; rows are sorted by user then time."""
        ptr = np.concatenate([[0], np.cumsum(np.bincount(self.user, minlength=self.n_users))])
        starts, lens = ptr[users], ptr[users + 1] - ptr[users]
        indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        idx = np.arange(indptr[-1]) - np.repeat(indptr[:-1] - starts, lens)
        now_arr = np.broadcast_to(np.asarray(now, dtype=np.int64), (len(users),)).copy()
        return Histories(indptr, self.item[idx], self.ts[idx], self.positive[idx], now_arr, self.n_items)

    def k_core(self, k: int) -> sp.csr_matrix:
        """User x item matrix of positives where every kept user and item has at least k of them."""
        u, i = self.user[self.positive], self.item[self.positive]
        while True:
            keep = (np.bincount(u, minlength=self.n_users)[u] >= k) & (
                np.bincount(i, minlength=self.n_items)[i] >= k
            )
            if keep.all():
                break
            u, i = u[keep], i[keep]
        data = np.ones(len(u), dtype=np.float32)
        return sp.csr_matrix((data, (u, i)), shape=(self.n_users, self.n_items))


def segment_of(n_history: np.ndarray) -> np.ndarray:
    return np.where(n_history >= 5, "warm", np.where(n_history >= 1, "cold", "new"))


def eval_set(
    log: Interactions, cutoff: int, end: int, max_per_segment: int = 10_000, seed: int = SEED
) -> EvalSet:
    """Users with at least one positive in [cutoff, end); histories stop strictly before the cutoff."""
    past = log.before(cutoff)
    n_hist = np.bincount(past.user, minlength=log.n_users)
    in_window = (log.ts >= cutoff) & (log.ts < end) & log.positive
    candidates = np.unique(log.user[in_window])
    seg = segment_of(n_hist[candidates])
    rng = np.random.default_rng(seed)
    chosen = []
    for s in SEGMENTS:
        pool = candidates[seg == s]
        chosen.append(np.sort(rng.choice(pool, min(max_per_segment, len(pool)), replace=False)))
    users = np.concatenate(chosen)
    row_of = np.full(log.n_users, -1)
    row_of[users] = np.arange(len(users))
    keep = in_window & (row_of[log.user] >= 0)
    targets = sp.csr_matrix(
        (np.ones(keep.sum(), dtype=np.float32), (row_of[log.user[keep]], log.item[keep])),
        shape=(len(users), log.n_items),
    )
    return EvalSet(users, past.histories(users, cutoff), targets, segment_of(n_hist[users]))


def cutoffs() -> tuple[int, int, int]:
    return epoch(DATA_CFG.val_start), epoch(DATA_CFG.test_start), epoch(DATA_CFG.test_end)


def leave_last_out(
    log: Interactions, n_users: int = 10_000, seed: int = SEED
) -> tuple[Interactions, EvalSet]:
    """Hold out the last positive of sampled users with >= 5 interactions; history = what came before it."""
    n = np.bincount(log.user, minlength=log.n_users)
    pos_idx = np.flatnonzero(log.positive)
    last = np.full(log.n_users, -1)
    last[log.user[pos_idx]] = pos_idx  # rows are time-ordered, so the final write is the last positive
    pool = np.flatnonzero((n >= 5) & (last >= 0))
    users = np.sort(np.random.default_rng(seed).choice(pool, min(n_users, len(pool)), replace=False))
    t_out = np.full(log.n_users, np.iinfo(np.int64).max)
    t_out[users] = log.ts[last[users]]
    train = log.select(log.ts < t_out[log.user])  # drops the target and everything at or after it
    has_past = np.bincount(train.user, minlength=log.n_users)[users] > 0
    users = users[has_past]
    targets = sp.csr_matrix(
        (np.ones(len(users), dtype=np.float32), (np.arange(len(users)), log.item[last[users]])),
        shape=(len(users), log.n_items),
    )
    hist = train.histories(users, log.ts[last[users]])
    return train, EvalSet(users, hist, targets, np.full(len(users), "warm"))
