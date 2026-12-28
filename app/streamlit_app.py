"""Demo app. Uses the full local bundle if there is one, otherwise the small public demo bundle."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.download import main as download  # noqa: E402
from recsys.service import Recommender  # noqa: E402

st.set_page_config(page_title="Hybrid recommender", page_icon="🎮", layout="wide")
BLUE, GREY = "#2a78d6", "#898781"


DEMO = Path(__file__).with_name("demo_bundle")


@st.cache_resource(show_spinner="Loading the model. The first start downloads it, which can take a minute…")
def load() -> Recommender:
    path = os.environ.get("RECSYS_BUNDLE")
    if path is None and not (ROOT / "artifacts" / "models" / "LATEST").exists():
        # A fresh clone, for example on a free host: use the small bundle shipped with the app.
        path = str(DEMO)
        try:
            download(encoder_only=True)
        except OSError as e:  # the app still works, with keyword search only
            print(f"text encoder not available: {e}")
    return Recommender.load(Path(path) if path else None)


@st.cache_data
def report(name: str) -> dict:
    f = ROOT / "reports" / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data
def example_users(_rec: Recommender, version: str, n: int = 200) -> list[str]:
    """Users who came back after the training cutoff, drawn at random (not cherry-picked)."""
    b = _rec.b
    pool = np.flatnonzero((b.hist.lengths >= 5) & (b.hist.lengths <= 60) & (np.diff(b.future.indptr) > 0))
    pick = np.random.default_rng(0).choice(pool, min(n, len(pool)), replace=False)
    return [str(u) for u in b.user_ids[np.sort(pick)]]


def cards(
    items: list[dict], columns: int = 5, hits: set[str] = frozenset(), button: str | None = None
) -> None:
    for start in range(0, len(items), columns):
        for col, (n, r) in zip(
            st.columns(columns), enumerate(items[start : start + columns], start), strict=False
        ):
            with col.container(border=True):
                if r["image"]:
                    # Fixed height keeps the rows aligned whatever the photo's shape.
                    st.markdown(
                        f'<img src="{r["image"]}" alt="" style="width:100%;height:120px;'
                        'object-fit:contain;background:#fff;border-radius:4px">',
                        unsafe_allow_html=True,
                    )
                title = r["title"] if len(r["title"]) < 70 else r["title"][:68] + "…"
                st.markdown(f"**{title.replace('$', chr(92) + '$')}**")
                st.caption(r["category"] + (f" · \\${r['price']:.2f}" if r["price"] else ""))
                if r["item_id"] in hits:
                    st.success("Bought later", icon="✅")
                if r.get("reason"):
                    st.markdown(f"_{r['reason']}_".replace("$", "\\$"))
                if button and st.button(button, key=f"{button}-{n}-{r['item_id']}"):
                    st.session_state.clicks.append(r["item_id"])
                    st.rerun()


def pick_user(rec: Recommender) -> tuple:
    users = example_users(rec, rec.b.version)
    user = st.selectbox("Customer", users, format_func=lambda u: u if u.startswith("demo") else f"{u[:10]}…")
    u = int(np.searchsorted(rec.b.user_ids, user))
    future = {rec.b.items.item_id[i] for i in rec.b.future[u].indices}
    return user, rec.user_history(user), future


def user_view(rec: Recommender) -> None:
    st.header("Recommendations for a customer")
    _, hist, future = pick_user(rec)
    st.subheader("Recommended")
    cards(rec.recommend(hist, 10), hits=future)
    st.caption(
        "“Bought later” marks an item the customer really bought after the model's training cutoff. "
        "Most lists have none: predicting the exact next purchase among all products is hard."
    )
    st.subheader(f"Purchase history ({len(hist.items)}, newest first)")
    order = hist.items[::-1][:15]
    cards([rec.item(int(i)) for i in order])


def compare_view(rec: Recommender) -> None:
    st.header("Same customer, four models")
    _, hist, future = pick_user(rec)
    for col, (name, items) in zip(st.columns(4), rec.compare(hist, 8).items(), strict=True):
        with col:
            st.subheader(name)
            cards(items, columns=1, hits=future)


def item_view(rec: Recommender) -> None:
    st.header("Similar items")
    q = st.text_input("Find a product", "controller")
    found = rec.search(q, 20, "bm25") if q else []
    if not found:
        st.info("No product matches these words. Try another one.")
        return
    item = st.selectbox("Product", found, format_func=lambda r: r["title"][:110])
    cards([item], columns=5)
    st.subheader("Closest by title, category and description")
    cards(rec.similar(item["item_id"], 10))


def search_view(rec: Recommender) -> None:
    st.header("Search in English, French or Arabic")
    if rec.encoder is None:
        st.warning("The multilingual text model is not installed, so only keyword search is available.")
    examples = ["manette sans fil pour PS4", "wireless headset with microphone", "عجلة قيادة لألعاب السباق"]
    st.caption("Try: " + " · ".join(examples))
    q = st.text_input("Search", examples[0])
    labels = {"vector": "By meaning", "bm25": "By keyword", "hybrid": "Both"}
    mode = st.radio("Ranking", list(labels), format_func=labels.get, horizontal=True)
    if q:
        cards(rec.search(q, 10, mode))


def cold_view(rec: Recommender) -> None:
    st.header("Cold-start simulator")
    st.write("You are a new visitor. Click a few items and watch the list adapt.")
    st.session_state.setdefault("clicks", [])
    clicks = st.session_state.clicks
    if clicks:
        st.subheader("You viewed")
        cards([rec.item(rec.item_of[c]) for c in clicks[-5:]])
        if st.button("Start over"):
            st.session_state.clicks = []
            st.rerun()
    st.subheader("Recommended for you" if clicks else "Popular right now")
    cards(rec.recommend(rec.session_history(clicks), 10, verb="viewed"), button="View")


def metrics_view(_: Recommender) -> None:
    st.header("Offline results")
    res = report("results_temporal")
    if not res:
        st.info("No results yet. Run: uv run python tasks.py evaluate")
        return
    names = {"warm": "5+ purchases", "cold": "1–4 purchases", "new": "No purchase"}
    seg = st.radio("Customer history", list(res["segments"]), format_func=names.get, horizontal=True)
    table = pd.DataFrame(res["segments"][seg]).T
    st.caption(f"{int(table.n_users.iloc[0]):,} test customers. Models saw nothing after 30 November 2022.")
    k = st.radio("List length", [10, 20], horizontal=True)
    cols = ["recall", "ndcg", "map", "hitrate", "mrr", "coverage", "diversity", "novelty", "head_share"]
    shown = table[[f"{c}@{k}" for c in cols]].style.format("{:.4f}", na_rep="none")
    best = [f"{c}@{k}" for c in cols[:5]]
    st.dataframe(shown.highlight_max(subset=best, props="font-weight:bold"), height=35 * (len(table) + 1) + 3)
    st.subheader("Accuracy against variety")
    x = st.selectbox(
        "Compare accuracy with",
        ["coverage", "diversity", "novelty", "head_share"],
        format_func={
            "coverage": "Coverage (share of catalogue shown)",
            "diversity": "Diversity",
            "novelty": "Novelty",
            "head_share": "Popularity bias (share of top 1% items)",
        }.get,
    )
    d = table.reset_index(names="model").rename(columns={f"{x}@{k}": "x", f"ndcg@{k}": "ndcg"})
    d["hybrid"] = d.model.str.startswith("Hybrid")
    # The hybrid variants sit on top of each other: label the final one, the tooltip names the others.
    d["label"] = d.model.where(~d.hybrid | d.model.str.contains("MMR"), "")
    base = alt.Chart(d).encode(
        x=alt.X(
            "x:Q", title=x.replace("_", " ").capitalize() + f"@{k}", scale=alt.Scale(zero=False, padding=30)
        ),
        y=alt.Y("ndcg:Q", title=f"NDCG@{k}"),
        tooltip=["model", alt.Tooltip("x:Q", format=".4f", title=x), alt.Tooltip("ndcg:Q", format=".4f")],
    )
    color = alt.Color("hybrid:N", scale=alt.Scale(domain=[True, False], range=[BLUE, GREY]), legend=None)
    st.altair_chart(
        (
            base.mark_circle(size=110, opacity=1).encode(color=color)
            + base.mark_text(color=GREY, align="left", dx=9, dy=-7).encode(text="label")
        ).properties(height=420),
        width="stretch",
    )
    st.caption(
        "Blue: hybrid models. Offline metrics reward guessing past behaviour; they do not measure the "
        "effect of showing the recommendations."
    )


PAGES = {
    "Customer": user_view,
    "Compare models": compare_view,
    "Similar items": item_view,
    "Search": search_view,
    "Cold start": cold_view,
    "Results": metrics_view,
}


def main() -> None:
    rec = load()
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption(f"Model {rec.b.version} · {len(rec.titles):,} products")
    st.sidebar.caption("Data: Amazon Reviews 2023, Video Games (McAuley Lab). Images are served by Amazon.")
    PAGES[page](rec)


main()
