"""Multilingual text encoder (multilingual-e5-small, int8 ONNX) on CPU. No PyTorch needed."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from recsys.config import MODEL_CACHE

DIM = 384


class TextEncoder:
    def __init__(self, path: Path | None = None, max_len: int = 96, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = path or MODEL_CACHE / "e5-small"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(1, (os.cpu_count() or 2) // 2)
        self.session = ort.InferenceSession(
            str(path / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_len)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _encode(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        v = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    def passages(self, texts: list[str], batch: int = 32, log_every: int = 0) -> np.ndarray:
        """Encode item texts. Sorted by length so that batches carry little padding."""
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.empty((len(texts), DIM), dtype=np.float32)
        for n, s in enumerate(range(0, len(texts), batch)):
            idx = order[s : s + batch]
            out[idx] = self._encode([f"passage: {texts[i]}" for i in idx])
            if log_every and n % log_every == 0:
                print(f"  encoded {s + len(idx)}/{len(texts)}", flush=True)
        return out

    def query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}"])[0]
