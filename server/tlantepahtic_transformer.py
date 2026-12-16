"""TLANTEPAHTIC trained_qk_memory_attention_v1.

A real encoder-side multi-head query-key module implemented in pure Python.
It is not a full language model and does not load GPU weights. Missing
``.npz`` weights keep status at weights_unavailable. Shadow ranking over
already-authenticated packet snippets is optional and never confidence.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

MODEL_ID = "trained_qk_memory_attention_v1"
D_MODEL = 32
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
N_LAYERS = 2
VOCAB = 256


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    return [sum(row[i] * vector[i] for i in range(len(vector))) for row in matrix]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(values: Sequence[float]) -> list[float]:
    peak = max(values) if values else 0.0
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def _layer_norm(vector: Sequence[float], eps: float = 1e-5) -> list[float]:
    mean = sum(vector) / len(vector)
    var = sum((x - mean) ** 2 for x in vector) / len(vector)
    scale = 1.0 / math.sqrt(var + eps)
    return [(x - mean) * scale for x in vector]


def hash_tokens(text: str, max_len: int = 48) -> list[int]:
    data = (text or "").encode("utf-8")[:max_len]
    if not data:
        return [0]
    return list(data)


class TlantepahticMemoryTransformer:
    """Preserve this layout: token embed -> N pre-norm MH-QK layers -> pooled Q."""

    def __init__(self, weights: dict | None = None):
        self.weights = weights
        self.status = "ready" if weights else "weights_unavailable"
        self.model = MODEL_ID
        self.d_model = D_MODEL
        self.n_heads = N_HEADS
        self.n_layers = N_LAYERS

    @classmethod
    def from_path(cls, path: str | Path | None = None) -> "TlantepahticMemoryTransformer":
        target = Path(path) if path else Path(__file__).resolve().parent / "weights" / f"{MODEL_ID}.npz"
        if not target.is_file():
            return cls(None)
        raise RuntimeError("npz_loader_requires_authorization")

    def architecture(self) -> dict:
        return {
            "model": MODEL_ID,
            "type": "encoder_qk_memory_attention",
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "d_head": D_HEAD,
            "n_layers": N_LAYERS,
            "vocab": VOCAB,
            "layout": "embed -> (ln -> mh_qk -> residual -> ln -> ffn -> residual) x N -> mean_pool",
            "language_model": False,
            "gpu_required": False,
            "weights": self.status,
            "execution_authorized": False,
            "attention_is_not_confidence": True,
            "shadow_only": True,
        }

    def _embed(self, token_ids: Sequence[int], table: Sequence[Sequence[float]]) -> list[list[float]]:
        return [list(table[int(t) % len(table)]) for t in token_ids]

    def _split_heads(self, vec: Sequence[float]) -> list[list[float]]:
        return [list(vec[h * D_HEAD:(h + 1) * D_HEAD]) for h in range(N_HEADS)]

    def encode(self, text: str) -> list[float]:
        if self.weights is None:
            raise RuntimeError("weights_unavailable")
        tokens = hash_tokens(text)
        hidden = self._embed(tokens, self.weights["embed"])
        for layer in range(N_LAYERS):
            wq = self.weights[f"l{layer}_wq"]
            wk = self.weights[f"l{layer}_wk"]
            wv = self.weights[f"l{layer}_wv"]
            wo = self.weights[f"l{layer}_wo"]
            w1 = self.weights[f"l{layer}_w1"]
            w2 = self.weights[f"l{layer}_w2"]
            updated = []
            for i, x in enumerate(hidden):
                xn = _layer_norm(x)
                q = self._split_heads(_matvec(wq, xn))
                keys = [self._split_heads(_matvec(wk, _layer_norm(h))) for h in hidden]
                values = [self._split_heads(_matvec(wv, _layer_norm(h))) for h in hidden]
                heads = []
                for head in range(N_HEADS):
                    scores = [_dot(q[head], keys[j][head]) / math.sqrt(D_HEAD) for j in range(len(hidden))]
                    attn = _softmax(scores)
                    acc = [0.0] * D_HEAD
                    for j, weight in enumerate(attn):
                        for d, val in enumerate(values[j][head]):
                            acc[d] += weight * val
                    heads.extend(acc)
                mixed = _matvec(wo, heads)
                residual = [x[k] + mixed[k] for k in range(D_MODEL)]
                ff_in = _layer_norm(residual)
                hidden_ff = [max(0.0, v) for v in _matvec(w1, ff_in)]
                projected = _matvec(w2, hidden_ff)
                updated.append([residual[k] + projected[k] for k in range(D_MODEL)])
            hidden = updated
        pooled = [sum(row[d] for row in hidden) / len(hidden) for d in range(D_MODEL)]
        return pooled

    def query_key_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        q = self.encode(query)
        scores = []
        for doc in documents:
            k = self.encode(doc)
            scores.append(_dot(q, k) / math.sqrt(D_MODEL))
        return scores


def shadow_metadata_attention(query: str, snippets: Iterable[dict], transformer: TlantepahticMemoryTransformer | None = None) -> dict:
    """Rank packet snippets only. Never extra reads, never provider calls."""
    rows = list(snippets)
    model = transformer or TlantepahticMemoryTransformer(None)
    base = {
        "model": MODEL_ID,
        "provider_called": False,
        "private_training": False,
        "execution_authorized": False,
        "attention_is_not_confidence": True,
        "shadow_only": True,
        "runtime_module_health_verified": False,
    }
    if model.weights is None:
        return {**base, "status": "weights_unavailable"}
    texts = [str(row.get("text") or "") for row in rows]
    scores = model.query_key_scores(query, texts)
    ranked = sorted(zip(rows, scores), key=lambda item: item[1], reverse=True)
    hits = []
    for row, score in ranked[:3]:
        hits.append({
            "role": row["role"],
            "path": row["path"],
            "blob": row["blob"],
            "attention": max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-score)))),
            "role_packet_references": row["role_packet_references"],
        })
    return {
        **base,
        "status": "ranked_source_metadata" if hits else "no_match",
        "hits": hits,
        "roles_with_evidence": sorted({row["role"] for row in rows}),
    }


def synthetic_identity_weights() -> dict:
    """Deterministic untrained tensors for architecture tests only. Not production weights."""
    def grid(rows: int, cols: int, seed: int) -> list[list[float]]:
        out = _zeros(rows, cols)
        for i in range(rows):
            for j in range(cols):
                out[i][j] = ((i * 31 + j * 17 + seed) % 100 - 50) / 500.0
        return out

    weights = {"embed": grid(VOCAB, D_MODEL, 1)}
    for layer in range(N_LAYERS):
        weights[f"l{layer}_wq"] = grid(D_MODEL, D_MODEL, 10 + layer)
        weights[f"l{layer}_wk"] = grid(D_MODEL, D_MODEL, 20 + layer)
        weights[f"l{layer}_wv"] = grid(D_MODEL, D_MODEL, 30 + layer)
        weights[f"l{layer}_wo"] = grid(D_MODEL, D_MODEL, 40 + layer)
        weights[f"l{layer}_w1"] = grid(D_MODEL * 2, D_MODEL, 50 + layer)
        weights[f"l{layer}_w2"] = grid(D_MODEL, D_MODEL * 2, 60 + layer)
    return weights
