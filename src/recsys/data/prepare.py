"""Raw files -> compact parquet tables + data card numbers."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import orjson
import pandas as pd

from recsys.config import DATA_CFG, PROCESSED, RAW, REPORTS

# The only product families in this catalogue that are used up and bought again.
CONSUMABLE = re.compile(
    r"\b(gift card|subscription|membership|game time|currency card|prepaid|wallet|v-bucks|robux"
    r"|(?:aaa?|alkaline|coin cell) batter(?:y|ies))\b",
    re.I,
)


def epoch(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").timestamp())


def _first_url(images: list[dict[str, Any]]) -> str | None:
    for im in images:
        if im.get("variant") == "MAIN":
            return im.get("large") or im.get("thumb")
    return (images[0].get("large") or images[0].get("thumb")) if images else None


def _price(value: Any) -> float:
    m = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", "")) if value is not None else None
    return float(m.group()) if m else float("nan")


def parse_item(r: dict[str, Any]) -> dict[str, Any]:
    """Keep what a shop would know at launch; the crawl-time rating summaries are dropped on purpose."""
    cats = [c for c in r.get("categories") or [] if c != "Video Games"]
    title = (r.get("title") or "").strip()
    body = " ".join([*(r.get("features") or []), *(r.get("description") or [])])
    body = re.sub(r"<[^>]+>|\s+", " ", body).strip()
    return {
        "item_id": r["parent_asin"],
        "title": title,
        "category": " > ".join(cats[:2]) or "Unknown",
        "category_path": " > ".join(cats),
        "description": body[:600],
        "price": _price(r.get("price")),
        "image": _first_url(r.get("images") or []),
        "store": r.get("store"),
        "available_date": (r.get("details") or {}).get("Date First Available"),
        "consumable": bool(CONSUMABLE.search(title)),
    }


def item_text(items: pd.DataFrame) -> list[str]:
    """Text given to the encoder and to BM25: title, then category, then description."""
    return [
        f"{t}. {c}. {d}".strip()
        for t, c, d in zip(items.title, items.category_path, items.description, strict=True)
    ]


def gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def main() -> None:
    lo, hi = epoch(DATA_CFG.start), epoch(DATA_CFG.test_end)
    raw = pd.read_csv(RAW / "ratings.csv")
    raw["ts"] = raw.timestamp // 1000
    df = raw[(raw.ts >= lo) & (raw.ts < hi)].drop_duplicates(["user_id", "parent_asin"])
    n_window = len(df)

    wanted = set(df.parent_asin.unique())
    rows = []
    with open(RAW / "meta.jsonl", "rb") as f:
        for line in f:
            r = orjson.loads(line)
            if r["parent_asin"] in wanted and (r.get("title") or "").strip():
                rows.append(parse_item(r))
    items = pd.DataFrame(rows).drop_duplicates("item_id").sort_values("item_id").reset_index(drop=True)
    items["available_ts"] = (
        pd.to_datetime(items.pop("available_date"), format="%B %d, %Y", errors="coerce", utc=True)
        .astype("datetime64[s, UTC]")
        .astype("int64")
        .where(lambda s: s > 0, 0)
    )

    df = df[df.parent_asin.isin(items.item_id)].copy()
    users = np.sort(df.user_id.unique())
    df["user"] = np.searchsorted(users, df.user_id.to_numpy()).astype(np.int32)
    df["item"] = items.item_id.searchsorted(df.parent_asin).astype(np.int32)
    df["rating"] = df.rating.astype(np.float32)
    df = df[["user", "item", "rating", "ts"]].sort_values(["user", "ts", "item"], ignore_index=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "interactions.parquet")
    items.to_parquet(PROCESSED / "items.parquet")
    pd.DataFrame({"user_id": users}).to_parquet(PROCESSED / "users.parquet")

    per_item = np.bincount(df["item"], minlength=len(items))
    per_user = np.bincount(df["user"])
    top = np.sort(per_item)[::-1]
    card = {
        "raw_ratings": len(raw),
        "raw_users": int(raw.user_id.nunique()),
        "raw_items": int(raw.parent_asin.nunique()),
        "raw_first": str(pd.Timestamp(raw.ts.min(), unit="s").date()),
        "raw_last": str(pd.Timestamp(raw.ts.max(), unit="s").date()),
        "interactions_in_window": n_window,
        "dropped_no_metadata": n_window - len(df),
        "interactions": len(df),
        "users": len(users),
        "items": len(items),
        "first": str(pd.Timestamp(df.ts.min(), unit="s").date()),
        "last": str(pd.Timestamp(df.ts.max(), unit="s").date()),
        "sparsity": 1 - len(df) / (len(users) * len(items)),
        "positive_share": float((df.rating >= DATA_CFG.min_rating).mean()),
        "users_1_interaction": float((per_user == 1).mean()),
        "users_5plus": int((per_user >= 5).sum()),
        "items_under_5": float((per_item < 5).mean()),
        "share_top_1pct_items": float(top[: len(top) // 100].sum() / len(df)),
        "share_top_20pct_items": float(top[: len(top) // 5].sum() / len(df)),
        "gini_items": gini(per_item),
        "with_description": float((items.description.str.len() > 0).mean()),
        "with_category": float((items.category != "Unknown").mean()),
        "with_price": float(items.price.notna().mean()),
        "with_image": float(items.image.notna().mean()),
        "with_launch_date": float((items.available_ts > 0).mean()),
        "consumable_items": int(items.consumable.sum()),
        "categories": int(items.category.nunique()),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))
