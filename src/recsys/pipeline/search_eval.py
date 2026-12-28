"""Search quality on 30 hand-written queries: 10 intents, each in English, French and Arabic.

Expected items are written as rules on the *title* (must match / must not match). They were fixed before
looking at results. Rules favour BM25 in English a little, since both read the same words.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from recsys.config import REPORTS
from recsys.pipeline.common import write_json
from recsys.search import MODES
from recsys.service import Recommender

QUERIES = Path(__file__).with_name("search_queries.json")


def expected(titles: np.ndarray, q: dict[str, str]) -> np.ndarray:
    def has(pattern: str) -> np.ndarray:
        rx = re.compile(rf"\b(?:{pattern})" if pattern != "." else ".", re.I)
        return np.array([bool(rx.search(t)) for t in titles])

    return has(q["title"]) & has(q["require"]) & ~has(q["exclude"])


def main() -> None:
    rec = Recommender.load()
    rows = []
    for q in json.loads(QUERIES.read_text(encoding="utf-8")):
        good = expected(rec.titles, q)
        for lang in ("en", "fr", "ar"):
            for mode in MODES:
                ids = rec.search_ids(q[lang], 10, mode)[0]
                hits = good[ids] if len(ids) else np.zeros(0, bool)
                first = int(np.flatnonzero(hits)[0]) + 1 if hits.any() else 0
                rows.append(
                    {
                        "intent": q["intent"],
                        "lang": lang,
                        "mode": mode,
                        "n_expected": int(good.sum()),
                        "precision@10": float(hits.sum() / 10),
                        "hit@10": float(hits.any()),
                        "mrr@10": 1 / first if first else 0.0,
                        "top": str(rec.titles[ids[0]])[:80] if len(ids) else None,
                    }
                )
    table = {
        f"{mode}/{lang}": {
            m: float(
                np.mean([r[m] for r in rows if r["mode"] == mode and (lang == "all" or r["lang"] == lang)])
            )
            for m in ("precision@10", "hit@10", "mrr@10")
        }
        for mode in MODES
        for lang in ("en", "fr", "ar", "all")
    }
    write_json(REPORTS / "search.json", {"summary": table, "queries": rows})
    for k, v in table.items():
        print(f"{k:<14}" + "  ".join(f"{m} {x:.3f}" for m, x in v.items()))
