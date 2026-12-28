import numpy as np
import pandas as pd

from recsys.config import DAY
from recsys.data.split import Histories, Interactions, eval_set, leave_last_out
from tests.conftest import CUT, T0


def test_no_test_interaction_before_the_cutoff(shop):
    log, _, _ = shop
    assert log.before(CUT).ts.max() < CUT
    ev = eval_set(log, CUT, CUT + 100 * DAY)
    assert (ev.hist.ts < CUT).all()
    future = {(u, i) for u, i, t in zip(log.user, log.item, log.ts, strict=True) if t >= CUT}
    past = {(u, i) for u, i, t in zip(log.user, log.item, log.ts, strict=True) if t < CUT}
    rows, cols = ev.targets.nonzero()
    pairs = set(zip(ev.users[rows], cols, strict=True))
    assert pairs and pairs <= future and not pairs & past


def test_targets_are_positive_and_segments_match_history(shop):
    log, _, _ = shop
    ev = eval_set(log, CUT, CUT + 100 * DAY)
    good = {(u, i) for u, i, p in zip(log.user, log.item, log.positive, strict=True) if p}
    rows, cols = ev.targets.nonzero()
    assert set(zip(ev.users[rows], cols, strict=True)) <= good
    n = ev.hist.lengths
    assert (n[ev.segment == "warm"] >= 5).all() and (n[ev.segment == "new"] == 0).all()
    assert ((n[ev.segment == "cold"] >= 1) & (n[ev.segment == "cold"] <= 4)).all()


def test_k_core(shop):
    m = shop[0].before(CUT).k_core(3)
    per_user, per_item = np.diff(m.indptr), np.bincount(m.indices, minlength=m.shape[1])
    assert m.nnz and per_user[per_user > 0].min() >= 3 and per_item[per_item > 0].min() >= 3


def test_leave_last_out_history_precedes_target(shop):
    log, _, _ = shop
    train, ev = leave_last_out(log, 50)
    held = set(zip(ev.users, ev.targets.indices, strict=True))
    assert len(held) == len(ev.users)
    assert not held & set(zip(train.user, train.item, strict=True))
    assert (ev.hist.ts < np.repeat(ev.hist.now, ev.hist.lengths)).all()


def test_history_weights_by_hand():
    df = pd.DataFrame(
        {
            "user": [0, 0, 1],
            "item": [2, 0, 1],
            "rating": [5.0, 5.0, 1.0],
            "ts": [T0 - 20 * DAY, T0 - 10 * DAY, T0 - DAY],
        }
    )
    h = Interactions(df, 2, 3).histories(np.array([1, 0]), T0)
    np.testing.assert_allclose(h.weights(10).toarray(), [[0, 0, 0], [0.5, 0, 0.25]])  # rating 1 is no signal
    np.testing.assert_allclose(h.seen().toarray(), [[0, 1, 0], [1, 0, 1]])  # ... but it is a purchase


def test_session_histories():
    h = Histories.from_lists([[1, 2], []], T0, 4)
    np.testing.assert_allclose(h.weights(30).toarray(), [[0, 1, 1, 0], [0, 0, 0, 0]])
