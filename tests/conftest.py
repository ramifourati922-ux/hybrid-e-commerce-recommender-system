"""A tiny synthetic shop, so that tests and CI need no download."""

import numpy as np
import pandas as pd
import pytest

from recsys.config import DAY
from recsys.data.split import Interactions

N_USERS, N_ITEMS, T0 = 300, 120, 1_600_000_000
CUT = T0 + 300 * DAY


@pytest.fixture(scope="session")
def shop():
    """Users prefer one of 4 categories. Items 110-119 are launched after CUT."""
    rng = np.random.default_rng(0)
    cat = np.arange(N_ITEMS) % 4
    rows = []
    for u in range(N_USERS):
        n = 0 if u < 0 else int(rng.integers(1, 16))
        seen = set()
        for t in np.sort(rng.integers(0, 365, n)):
            pool = [
                i
                for i in range(N_ITEMS if t >= 300 else 110)
                if i not in seen and (cat[i] == u % 4 or rng.random() < 0.1)
            ]
            i = int(rng.choice(pool))
            seen.add(i)
            rows.append((u, i, float(rng.choice([2, 4, 5], p=[0.1, 0.4, 0.5])), T0 + int(t) * DAY))
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"]).sort_values(["user", "ts", "item"])
    emb = np.eye(4)[cat] + rng.normal(0, 0.2, (N_ITEMS, 4))
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
    items = pd.DataFrame(
        {
            "item_id": [f"I{i:03d}" for i in range(N_ITEMS)],
            "title": [f"Item {i} of kind {c}" for i, c in enumerate(cat)],
            "category": [f"Cat{c}" for c in cat],
            "category_path": [f"Cat{c}" for c in cat],
            "description": "",
            "price": np.where(np.arange(N_ITEMS) % 7 == 0, np.nan, 10.0 + np.arange(N_ITEMS)),
            "image": None,
            "store": "S",
            "available_ts": T0,
            "consumable": np.arange(N_ITEMS) == 3,
        }
    )
    return Interactions(df, N_USERS, N_ITEMS), items, emb
