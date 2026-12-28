"""Encode the catalogue once and cache it. Resumable: finished chunks are kept on disk."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from recsys.config import PROCESSED
from recsys.data.prepare import item_text
from recsys.models.encoder import TextEncoder

CHUNK = 8192
MAX_LEN = 64  # tokens: the title, the category and the start of the description


def main() -> None:
    texts = item_text(pd.read_parquet(PROCESSED / "items.parquet"))
    key = hashlib.sha256(("\x00".join(texts) + str(MAX_LEN)).encode()).hexdigest()[:12]
    out, stamp = PROCESSED / "embeddings.npy", PROCESSED / "embeddings.key"
    if out.exists() and stamp.exists() and stamp.read_text() == key:
        print("embeddings cached")
        return
    parts = PROCESSED / f"emb_{key}"
    parts.mkdir(parents=True, exist_ok=True)
    encoder = None
    files = []
    for s in range(0, len(texts), CHUNK):
        f = parts / f"{s:07d}.npy"
        files.append(f)
        if not f.exists():
            encoder = encoder or TextEncoder(max_len=MAX_LEN)
            np.save(f, encoder.passages(texts[s : s + CHUNK]).astype(np.float16))
            print(f"embedded {min(s + CHUNK, len(texts))}/{len(texts)}", flush=True)
    emb = np.concatenate([np.load(f) for f in files])
    np.save(out, emb)
    stamp.write_text(key)
    for f in files:
        f.unlink()
    parts.rmdir()
    print("saved", emb.shape)
