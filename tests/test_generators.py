import numpy as np
import pytest

from recsys.data.split import Histories
from recsys.models.generators import (
    ALS,
    CategoryPopularity,
    ItemKNN,
    Popularity,
    Semantic,
    mask_seen,
    top_k,
)
from tests.conftest import CUT


@pytest.fixture(scope="module")
def past(shop):
    return shop[0].before(CUT)


def test_als_fold_in_matches_implicit(past):
    """Our request-time user vector must be the one the training library would compute."""
    from implicit.cpu.als import AlternatingLeastSquares

    ui = past.k_core(3)
    als = ALS.fit(ui, factors=8, reg=0.1, alpha=5.0, iterations=5)
    rows = np.flatnonzero(np.diff(ui.indptr))
    lib = AlternatingLeastSquares(factors=8, regularization=0.1, alpha=5.0, use_cg=False)
    lib.item_factors = als.y
    ours = np.stack([als.user_vector(ui[r].indices) for r in rows[:20]])
    np.testing.assert_allclose(ours, lib.recalculate_user(np.arange(20), ui[rows[:20]]), rtol=1e-2, atol=1e-3)


def test_als_contributions_sum_to_score(past):
    als = ALS.fit(past.k_core(3), factors=8, iterations=3)
    items = np.flatnonzero(als.known)[:4]
    assert als.contributions(items, 50).sum() == pytest.approx(als.user_vector(items) @ als.y[50], rel=1e-4)


def test_empty_history_yields_nothing_from_personal_generators(shop, past):
    h = Histories.from_lists([[]], CUT, past.n_items)
    ui = past.k_core(3)
    for g in (ALS.fit(ui, factors=4, iterations=1), ItemKNN.fit(ui), Semantic(shop[2])):
        assert not np.isfinite(g.score(h)).any()
    trend = Popularity(past, CUT)
    cat = shop[1].category.astype("category").cat.codes.to_numpy()
    first, _ = top_k(CategoryPopularity(trend.scores, cat).score(h), 10)
    assert (first >= 0).all()


def test_new_items_are_reachable_only_through_text(shop, past):
    h = Histories.from_lists([[1, 5]], CUT, past.n_items)
    ui = past.k_core(3)
    new = slice(110, 120)
    assert not np.isfinite(ALS.fit(ui, factors=4, iterations=1).score(h)[:, new]).any()
    assert not np.isfinite(ItemKNN.fit(ui).score(h)[:, new]).any()
    assert not np.isfinite(Popularity(past, CUT).score(h)[:, new]).any()
    assert np.isfinite(Semantic(shop[2]).score(h)[:, new]).all()


def test_personal_generators_find_the_right_category(shop, past):
    h = Histories.from_lists([[1, 5, 9]], CUT, past.n_items)  # all from category 1
    for g in (ItemKNN.fit(past.k_core(3), shrink=0), Semantic(shop[2])):
        items, _ = top_k(mask_seen(g.score(h), h), 5)
        assert (items[0] % 4 == 1).mean() >= 0.8


def test_top_k_and_seen_mask():
    s = np.array([[1.0, 3.0, 3.0, -np.inf]])
    items, _ = top_k(s, 4)
    assert items.tolist() == [[1, 2, 0, -1]]
    h = Histories.from_lists([[1, 2]], 0, 4)
    repeatable = np.array([False, False, True, False])
    assert np.isfinite(mask_seen(s.copy(), h, repeatable)).tolist() == [[True, False, True, False]]


def test_query_scores_keep_the_raw_embedding_order(shop):
    raw = shop[2]
    q = np.array([0.1, 0.9, -0.2, 0.3], dtype=np.float32)
    order = np.argsort(-Semantic(raw).query_scores(q), kind="stable")
    np.testing.assert_array_equal(order, np.argsort(-(raw @ q), kind="stable"))
