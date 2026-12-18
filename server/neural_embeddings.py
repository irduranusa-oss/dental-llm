"""Pinned, offline multilingual E5 inference. No downloads or API calls."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

MODEL_REPO = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILE = "onnx/model_qint8_avx512_vnni.onnx"
MODEL_SHA256 = "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88"
TOKENIZER_SHA256 = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"


class NeuralEmbeddingError(RuntimeError):
    pass


def verify_artifact(path: Path, expected: str) -> None:
    if not path.is_file():
        raise NeuralEmbeddingError("embedding_artifact_missing")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise NeuralEmbeddingError("embedding_artifact_digest_mismatch")


class LocalE5Encoder:
    """Actual pretrained 384-d model, CPU only, artifacts verified at load."""
    name = MODEL_REPO + "@" + MODEL_REVISION
    dim = 384
    neural = True

    def __init__(self, model_dir: str | Path, *, threads: int = 2):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise NeuralEmbeddingError("invalid_embedding_threads")
        root = Path(model_dir)
        verify_artifact(root / MODEL_FILE, MODEL_SHA256)
        verify_artifact(root / "tokenizer.json", TOKENIZER_SHA256)
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise NeuralEmbeddingError("embedding_dependencies_missing") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(root / MODEL_FILE), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._tok.enable_truncation(max_length=512)
        pad = self._tok.token_to_id("<pad>")
        if pad is None:
            raise NeuralEmbeddingError("embedding_padding_token_missing")
        self._tok.enable_padding(pad_id=pad, pad_token="<pad>")
        self._np = np

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if len(texts) > 128 or any(not isinstance(t, str) or not t.strip() or len(t) > 100_000 for t in texts):
            raise NeuralEmbeddingError("invalid_embedding_input")
        np = self._np
        result = []
        for off in range(0, len(texts), 8):
            encoded = self._tok.encode_batch([prefix + t for t in texts[off:off+8]])
            feeds = {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
            }
            hidden = self._session.run(["last_hidden_state"], feeds)[0]
            mask = feeds["attention_mask"][..., None]
            if hidden.shape != (*mask.shape[:2], self.dim):
                raise NeuralEmbeddingError("invalid_embedding_shape")
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(pooled).all() or (norms <= 0).any():
                raise NeuralEmbeddingError("invalid_embedding_values")
            result.extend((pooled / norms).tolist())
        return result

    def encode_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, "query: ")

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, "passage: ")
