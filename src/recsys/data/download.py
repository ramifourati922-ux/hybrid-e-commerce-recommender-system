"""Download the raw files (about 700 MB in total) and the ONNX text encoder (about 135 MB)."""

from __future__ import annotations

import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recsys.config import DATA_CFG, MODEL_CACHE, RAW

HF = "https://huggingface.co"
DATASET = f"{HF}/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
ENCODER = f"{HF}/Xenova/multilingual-e5-small/resolve/main"

DATA_FILES = {
    RAW / "ratings.csv": f"{DATASET}/benchmark/0core/rating_only/{DATA_CFG.category}.csv",
    RAW / "meta.jsonl": f"{DATASET}/raw/meta_categories/meta_{DATA_CFG.category}.jsonl",
}
ENCODER_FILES = {
    MODEL_CACHE / "e5-small" / "model_quantized.onnx": f"{ENCODER}/onnx/model_quantized.onnx",
    MODEL_CACHE / "e5-small" / "tokenizer.json": f"{ENCODER}/tokenizer.json",
}


def fetch(path: Path, url: str) -> None:
    """Download to a temporary name, then rename: a present file is always a complete file."""
    if path.exists():
        print(f"cached  {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
        expected = r.headers.get("Content-Length")
    if expected and tmp.stat().st_size != int(expected):
        raise OSError(f"incomplete download: {path.name}")
    tmp.rename(path)
    print(f"fetched {path.name} ({path.stat().st_size / 1e6:.0f} MB)")


def main(encoder_only: bool = False) -> None:
    files = ENCODER_FILES if encoder_only else {**DATA_FILES, **ENCODER_FILES}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda kv: fetch(*kv), files.items()))
