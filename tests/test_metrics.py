"""Metrics checked against values worked out by hand."""

import numpy as np
import pytest
import scipy.sparse as sp

from recsys.evaluation import metrics as M

# 6 items. User 0: targets {1, 3}, list [1, 2, 3] -> hits at ranks 1 and 3.
#          User 1: target {5},      list [0, 5, 4] -> hit at rank 2.
#          User 2: target {0},      list [1, 2, -] -> no hit, padded.
RECS = np.array([[1, 2, 3], [0, 5, 4], [1, 2, -1]])
TARGETS = sp.csr_matrix(np.array([[0, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]]))
L3 = 1 / np.log2(3)  # discount at rank 2


def test_per_user_accuracy_by_hand():
    m = M.per_user_accuracy(RECS, TARGETS, 3)
    np.testing.assert_allclose(m["recall"], [1, 1, 0])
    np.testing.assert_allclose(m["ndcg"], [(1 + 0.5) / (1 + L3), L3, 0])
    np.testing.assert_allclose(m["map"], [(1 / 1 + 2 / 3) / 2, 0.5, 0])
    np.testing.assert_allclose(m["hitrate"], [1, 1, 0])
    np.testing.assert_allclose(m["mrr"], [1, 0.5, 0])


def test_cutoff_changes_the_ideal():
    m = M.per_user_accuracy(RECS, TARGETS, 1)
    np.testing.assert_allclose(m["recall"], [0.5, 0, 0])
    np.testing.assert_allclose(m["ndcg"], [1, 0, 0])  # only one slot, so one hit is ideal
    np.testing.assert_allclose(m["map"], [1, 0, 0])


def test_beyond_accuracy_by_hand():
    counts = np.array([0, 7, 1, 1, 0, 3])
    assert M.coverage(RECS, 6) == 1.0
    assert M.coverage(RECS[:1], 6) == 0.5
    # top 1% of 6 items -> 1 item (item 1), which fills 2 of the 8 filled slots
    assert M.head_share(RECS, counts) == pytest.approx(2 / 8)
    # p = (count+1)/(7+1): items 1,2,3 -> 1, 1/4, 1/4 -> 0, 2, 2 bits
    assert M.novelty(RECS[:1], counts, 7) == pytest.approx(4 / 3)


def test_diversity_by_hand():
    emb = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
    # pairs (0,1): 0, (0,2): 1, (1,2): 1 -> 2/3 ; identical pair -> 0 ; single item is ignored
    recs = np.array([[0, 1, 2], [0, 1, -1], [2, -1, -1]])
    assert M.intra_list_diversity(recs, emb) == pytest.approx((2 / 3 + 0) / 2)


def test_evaluate_guards_and_averages():
    out = M.evaluate(RECS, TARGETS, np.ones(6), 3, ks=(3,))
    assert out["recall@3"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        M.evaluate(RECS, sp.csr_matrix((3, 6)), np.ones(6), 3, ks=(3,))
    with pytest.raises(ValueError):
        M.evaluate(RECS, TARGETS, np.ones(6), 3, ks=(10,))


def test_bootstrap_sign():
    mean, lo, hi = M.bootstrap_diff(np.ones(50), np.zeros(50), 100)
    assert (mean, lo, hi) == (1, 1, 1)
