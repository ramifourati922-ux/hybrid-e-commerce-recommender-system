"""Request latency through the real ASGI app, one request at a time."""

from __future__ import annotations

import time

import numpy as np

from recsys.config import REPORTS, SEED
from recsys.pipeline.common import write_json

QUERIES = ["manette sans fil", "wireless headset", "يد تحكم لاسلكية", "racing wheel", "jeu de course"]


def main(n: int = 200) -> None:
    from fastapi.testclient import TestClient

    from recsys.api.main import app

    rng = np.random.default_rng(SEED)
    with TestClient(app) as client:
        rec = app.state.rec
        lengths = rec.b.hist.lengths
        warm = rec.b.user_ids[rng.choice(np.flatnonzero(lengths >= 5), n)]
        heavy = rec.b.user_ids[np.argsort(-lengths)[:n]]
        items = rec.b.items.item_id.to_numpy()[rng.choice(np.flatnonzero(rec.b.popularity > 20), (n, 3))]
        calls = {
            "GET /recommend (warm)": lambda i: client.get(f"/recommend/{warm[i]}"),
            "GET /recommend (200 heaviest users)": lambda i: client.get(f"/recommend/{heavy[i]}"),
            "GET /recommend (new user)": lambda i: client.get("/recommend/unknown"),
            "POST /recommend/session": lambda i: client.post(
                "/recommend/session", json={"item_ids": items[i].tolist()}
            ),
            "GET /similar": lambda i: client.get(f"/similar/{items[i][0]}"),
            "GET /search": lambda i: client.get("/search", params={"q": f"{QUERIES[i % 5]} {i}"}),
        }
        out = {}
        for name, call in calls.items():
            for i in range(5):
                call(i)
            ms = []
            for i in range(n):
                t = time.perf_counter()
                r = call(i)
                ms.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200, r.text
            out[name] = {f"p{p}": float(np.percentile(ms, p)) for p in (50, 95, 99)}
            print(f"{name:<38}" + "  ".join(f"{k} {v:6.1f} ms" for k, v in out[name].items()))
    write_json(REPORTS / "latency.json", {"requests_per_endpoint": n, "concurrency": 1, "results": out})
