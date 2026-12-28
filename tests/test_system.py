"""Candidates, features, ranker, cold start, rules, explanations and API on the synthetic shop."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.bundle import Bundle
from recsys.config import DAY, ROOT
from recsys.data.split import Histories, eval_set
from recsys.explain import pick_source
from recsys.models.hybrid import FEATURES, SOURCES, CandidateStage, Ranker
from recsys.models.postprocess import Rules, select
from recsys.pipeline.build import make_bundle
from recsys.pipeline.train_ranker import training_table
from recsys.search import BM25, fuse
from recsys.service import FeedbackStore, Recommender
from tests.conftest import CUT, N_ITEMS

F = {f: j for j, f in enumerate(FEATURES)}
PARAMS = {"als": {"factors": 8, "iterations": 5}, "knn": {"shrink": 1.0}}


@pytest.fixture(scope="module")
def stage(shop):
    log, items, emb = shop
    return CandidateStage.fit(log.before(CUT), CUT, items, emb, PARAMS, k_core=2)


@pytest.fixture(scope="module")
def ranker(shop, stage):
    ev = eval_set(shop[0], CUT, CUT + 100 * DAY)
    row, _, X, y = training_table(stage, ev)
    assert set(np.unique(y)) == {False, True}
    held = row % 4 == 0  # users, not rows: early stopping must not see its own training users

    def part(m):
        g = np.bincount(row[m])
        return X[m], y[m], g[g > 0]

    return Ranker.fit(*part(~held), *part(held), {"min_data_in_leaf": 20, "num_leaves": 7, "num_threads": 1})


@pytest.fixture(scope="module")
def bundle_path(shop, ranker, tmp_path_factory):
    log, items, emb = shop
    ids = np.array([f"U{u:03d}" for u in range(log.n_users)])
    b = make_bundle(log, items, emb, ids, CUT, CUT + 100 * DAY, PARAMS, ranker, Rules(), "test", k_core=2)
    path = tmp_path_factory.mktemp("bundle")
    b.save(path)
    return path


@pytest.fixture(scope="module")
def rec(bundle_path):
    return Recommender(Bundle.load(bundle_path))  # goes through save/load on purpose


@pytest.fixture(scope="module")
def client(rec, tmp_path_factory):
    from recsys.api.main import app, feedback_store, recommender

    store = FeedbackStore(tmp_path_factory.mktemp("fb") / "f.db")
    app.dependency_overrides[recommender] = lambda: rec
    app.dependency_overrides[feedback_store] = lambda: store
    yield TestClient(app)  # no lifespan: nothing is loaded from disk
    app.dependency_overrides.clear()


def warm_user(rec):
    return str(rec.b.user_ids[int(rec.b.hist.lengths.argmax())])


# -- candidates and features ------------------------------------------------------------------------


def test_candidates_are_the_union_with_sources(shop, stage):
    h = shop[0].before(CUT).histories(np.arange(20), CUT)
    c = stage.candidates(h, stage.scores(h), n=10)
    assert len(set(zip(c.row, c.item, strict=True))) == len(c.row)
    assert all(c.retrieved_by(j) for j in range(len(c.row)))
    np.testing.assert_array_equal(c.X[:, F["n_sources"]], (c.X[:, 5:10] > 0).sum(1))
    seen = h.seen()
    bought = np.asarray(seen[c.row, c.item]).ravel() > 0
    assert not (bought & ~stage.stats.consumable[c.item]).any()


def test_feature_values_by_hand(shop, stage):
    # Items 1 and 5 are both in category 1; bought 10 and 30 days before the cutoff.
    h = Histories(
        np.array([0, 2]),
        np.array([5, 1]),
        np.array([CUT - 30 * DAY, CUT - 10 * DAY]),
        np.array([True, True]),
        np.array([CUT]),
        N_ITEMS,
    )
    c = stage.candidates(h, stage.scores(h))
    same = stage.stats.cat[c.item] == 1
    assert (c.X[same, F["cat_share"]] == 1).all() and (c.X[~same, F["cat_share"]] == 0).all()
    assert (c.X[same, F["cat_days_since"]] == 10).all() and np.isnan(c.X[~same, F["cat_days_since"]]).all()
    assert (c.X[:, F["user_n"]] == 2).all() and (c.X[:, F["user_recency_days"]] == 10).all()
    assert not [f for f in FEATURES if "price" in f]  # crawl-time price leaks the future


def test_item_statistics_ignore_the_future(shop, stage):
    log, _, _ = shop
    np.testing.assert_array_equal(stage.stats.count, np.bincount(log.item[log.ts < CUT], minlength=N_ITEMS))
    assert (stage.stats.count[110:] == 0).all() and (stage.stats.trend[110:] == 0).all()


# -- cold start -------------------------------------------------------------------------------------


def test_new_user_gets_only_popularity_sources(rec):
    out = rec.recommend(rec.user_history("nobody"), 10)
    assert len(out) == 10
    assert {r["reason_source"] for r in out} <= {"trending", "category"}
    assert all(set(r["sources"]) <= {"trending", "category"} for r in out)


def test_recommendations_adapt_to_clicks(rec):
    base = rec.recommend(rec.session_history([]), 10)
    after = rec.recommend(rec.session_history(["I002", "I006"]), 10)
    kind = lambda recs: sum(int(r["item_id"][1:]) % 4 == 2 for r in recs)  # noqa: E731
    assert kind(after) > kind(base)


def test_new_items_enter_through_text_only(stage):
    h = Histories.from_lists([[1, 5]], CUT, N_ITEMS)
    c = stage.candidates(h, stage.scores(h))
    new = np.flatnonzero(stage.stats.count[c.item] == 0)
    assert len(new) and all(c.retrieved_by(j) == ["semantic"] for j in new)


# -- business rules ---------------------------------------------------------------------------------


def test_already_bought_items_are_excluded_unless_consumable(rec, stage):
    h = Histories.from_lists([[3, 7]], CUT, N_ITEMS)  # item 3 is a consumable
    s = stage.scores(h)
    assert np.isfinite(s["semantic"][0, 3]) and not np.isfinite(s["semantic"][0, 7])
    assert "I007" not in [r["item_id"] for r in rec.recommend(h, 20)]


def test_category_cap_stock_and_new_slots():
    n = 40
    items, cat = np.arange(n), np.repeat([0, 1], n // 2)
    scores, emb = -np.arange(n, dtype=float), np.eye(n, dtype=np.float32)
    rules = Rules(mmr_lambda=1.0, category_cap=0.6)
    top = select(items, scores, emb, cat, 10, rules)
    assert np.bincount(cat[top]).tolist() == [6, 4] and top[0] == 0
    stock = np.ones(n, bool)
    stock[0] = False
    assert 0 not in select(items, scores, emb, cat, 10, rules, in_stock=stock)
    # the cap never shortens the list when only one category is available
    assert len(select(items[:20], scores[:20], emb, cat, 10, rules)) == 10
    is_new = np.zeros(n, bool)
    is_new[39] = True
    out = select(items, scores, emb, cat, 10, Rules(new_item_slots=1), is_new=is_new)
    assert 39 in out and len(out) == 10


def test_mmr_prefers_the_different_item():
    emb = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    scores = np.array(
        [
            1.0,
            0.9,
            0.8,
        ]
    )
    pick = lambda lam: select(np.arange(3), scores, emb, np.arange(3), 2, Rules(lam, 1.0)).tolist()  # noqa: E731
    assert pick(1.0) == [0, 1] and pick(0.5) == [0, 2]


# -- explanations -----------------------------------------------------------------------------------


def test_reasons_are_faithful(rec, stage):
    for u in rec.b.user_ids[np.argsort(-rec.b.hist.lengths)[:25]]:
        h = rec.user_history(str(u))
        liked = {rec.b.items.item_id[i] for i in h.items[h.positive]}
        for r in rec.recommend(h, 10):
            assert r["reason_source"] in r["sources"]  # the quoted generator did retrieve the item
            if r["because_of"] is not None:
                assert r["because_of"] in liked  # the quoted item was really bought and liked
                i, ref = rec.item_of[r["item_id"]], rec.item_of[r["because_of"]]
                if r["reason_source"] == "knn":
                    assert rec.b.stage.knn.sim[ref, i] > 0  # and is linked to the recommendation


def test_reason_choice_by_hand():
    x, shap = np.ones(len(FEATURES)), np.zeros(len(FEATURES) + 1)
    shap[F["trending_score"]] = 1.0
    shap[F["knn_score"]] = 0.3
    assert pick_source(x, shap) == "knn"  # material personal reason
    shap[F["knn_score"]] = 0.1
    assert pick_source(x, shap) == "trending"  # too weak to be the honest reason
    shap[F["knn_score"]], x[F["knn_rr"]] = 5.0, 0.0
    assert pick_source(x, shap) == "trending"  # kNN did not retrieve the item


# -- bundle, search ---------------------------------------------------------------------------------


def test_demo_subset_keeps_als_scores(rec):
    b = rec.b
    u = int(b.hist.lengths.argmax())
    keep = np.union1d(b.hist.slice(u, u + 1).items, np.arange(60))
    small = b.subset(np.array([u]), keep, "small", ["demo-001"])
    full = b.stage.als.score(b.hist.slice(u, u + 1))[0, np.sort(keep)]
    np.testing.assert_allclose(small.stage.als.score(small.hist)[0], full, rtol=1e-4)
    assert Recommender(small).recommend(small.hist, 5)


def test_bm25_and_fusion():
    bm = BM25.fit(["red wireless controller", "blue controller case", "racing game", "لعبة سباق"])
    assert bm.score("wireless controller").argmax() == 0
    assert bm.score("سباق").argmax() == 3 and bm.score("zzz").sum() == 0
    ids, _ = fuse([np.array([1, 2]), np.array([2, 3])], 3)
    assert ids[0] == 2


# -- API contract -----------------------------------------------------------------------------------


def test_api_recommend(client, rec):
    r = client.get(f"/recommend/{warm_user(rec)}", params={"k": 7}).json()
    assert r["model_version"] == "test" and r["segment"] == "warm" and len(r["items"]) == 7
    assert {"item_id", "title", "score", "reason", "sources"} <= set(r["items"][0])
    assert len({i["item_id"] for i in r["items"]}) == 7
    assert set(r["items"][0]["sources"]) <= set(SOURCES)
    assert client.get("/recommend/nobody").json()["segment"] == "new"
    assert client.get("/recommend/nobody", params={"k": 0}).status_code == 422


def test_api_session_similar_search_health(client):
    s = client.post("/recommend/session", json={"item_ids": ["I001", "not-an-item"], "k": 5}).json()
    assert s["segment"] == "cold" and len(s["items"]) == 5
    sim = client.get("/similar/I001", params={"k": 5}).json()["items"]
    assert len(sim) == 5 and "I001" not in [i["item_id"] for i in sim]
    assert client.get("/similar/nope").status_code == 404
    assert client.get("/search", params={"q": "kind 2"}).json()["items"]  # falls back to BM25 without encoder
    assert client.get("/search", params={"q": ""}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_api_feedback(client):
    ok = {"user_id": "u", "item_id": "I001", "event": "click"}
    assert client.post("/feedback", json=ok).json() == {"stored": 1}
    assert client.post("/feedback", json={**ok, "event": "stare"}).status_code == 422
    assert client.post("/feedback", json={**ok, "item_id": "nope"}).status_code == 404


# -- demo app ---------------------------------------------------------------------------------------


def test_every_app_page_renders_and_clicks_adapt(bundle_path, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RECSYS_BUNDLE", str(bundle_path))
    monkeypatch.setattr("recsys.service.MODEL_CACHE", tmp_path)  # toy vectors: keyword search only
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
        assert at.header
    at.sidebar.radio[0].set_value("Cold start").run()
    at.button[0].click().run()
    assert not at.exception and len(at.session_state.clicks) == 1
    assert "You viewed" in [s.value for s in at.subheader]


def test_shipped_demo_bundle_runs_without_the_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr("recsys.service.MODEL_CACHE", tmp_path)
    demo = Recommender.load(ROOT / "app" / "demo_bundle")
    assert all(str(u).startswith("demo-") for u in demo.b.user_ids)  # no real user id is published
    assert len(demo.recommend(demo.user_history("demo-001"), 10)) == 10
    assert demo.search("wireless controller", 5)
