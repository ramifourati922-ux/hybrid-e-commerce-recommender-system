"""Download the raw files (about 700 MB in total) and the ONNX text encoder (about 135 MB)."""

from __future__ import annotations

import http.client
import shutil
import time
import urllib.error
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


def fetch(path: Path, url: str, attempts: int = 8, wait: float = 2.0) -> None:
    """Download to a temporary name, then rename: a present file is always a complete file.

    A dropped connection resumes where it stopped instead of starting over.
    """
    if path.exists():
        print(f"cached  {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                resumed = r.status == 206  # a server that ignores Range sends the whole file again
                total = int(r.headers["Content-Length"]) + (have if resumed else 0)
                with open(tmp, "ab" if resumed else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if tmp.stat().st_size == total:
                tmp.rename(path)
                print(f"fetched {path.name} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)
                return
        except urllib.error.HTTPError as e:
            if e.code == 416:  # the partial file does not match the remote one: start again
                tmp.unlink(missing_ok=True)
            elif e.code < 500 and e.code != 429:
                raise
        except (OSError, http.client.HTTPException) as e:
            print(f"  {path.name}: {e}", flush=True)
        done = tmp.stat().st_size / 1e6 if tmp.exists() else 0
        print(f"  {path.name}: interrupted at {done:.0f} MB, attempt {attempt + 1}/{attempts}", flush=True)
        time.sleep(wait)
    raise OSError(f"incomplete download: {path.name}")


def main(encoder_only: bool = False) -> None:
    files = ENCODER_FILES if encoder_only else {**DATA_FILES, **ENCODER_FILES}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda kv: fetch(*kv), files.items()))
