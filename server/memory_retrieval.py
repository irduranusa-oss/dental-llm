"""Hybrid retrieval over already-authenticated four-memory evidence.

Lexical BM25 + hashed n-gram projection + optional neural rerank.
Does not read beyond the supplied packet (additional_reads remains false).
Does not call OpenAI. pgvector is an inert adapter until explicitly enabled.
"""
from __future__ import annotations

import math
import hashlib
import re
from collections import Counter
from typing import Callable, Sequence

from server.tlantepahtic_transformer import TlantepahticMemoryTransformer
from server.nachgpt_contract import validate_fact_packet

MEMORY_ROLES = ("semantic", "procedural", "episodic", "operational")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


class HashedNgramEncoder:
    """Local CPU encoder. Not a trained sentence embedding model."""

    name = "hashed_ngram_projection_v1"
    dim = 64

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = tokenize(text)
            grams = tokens + ["_".join(tokens[i:i + 2]) for i in range(max(0, len(tokens) - 1))]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[h] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class BM25Index:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(doc) for doc in documents]
        self.k1 = k1
        self.b = b
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(set(doc))
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for doc in self.docs:
            tf = Counter(doc)
            dl = len(doc) or 1
            score = 0.0
            for term in q:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1) / denom)
            out.append(score)
        return out


def rrf(rank_lists: Sequence[Sequence[int]], k: int = 60) -> list[float]:
    n = max((max(lst) + 1 for lst in rank_lists if lst), default=0)
    scores = [0.0] * n
    for lst in rank_lists:
        for rank, idx in enumerate(lst):
            scores[idx] += 1.0 / (k + rank + 1)
    return scores


def _order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def packet_documents(fact_packet: dict) -> list[dict]:
    """Extract rankable snippets already present in the four-memory packet."""
    cats = (fact_packet or {}).get("categories") or {}
    training = cats.get("training") if isinstance(cats.get("training"), dict) else {}
    memory = training.get("memory_context") if isinstance(training, dict) else {}
    layers = memory.get("layers") if isinstance(memory, dict) else {}
    docs = []

    def add(role: str, path: str, text: str, extra: dict | None = None):
        ref = path.split("[", 1)[0]
        layer = layers.get(role) or {}
        if layer.get("status") != "packet_evidence_present" or ref not in (layer.get("references") or []):
            return
        blob = extra or {}
        docs.append({
            "role": role,
            "path": path,
            "text": text,
            "document_id": blob.get("document_id") or path,
            "score": blob.get("score"),
            "role_packet_references": list((layers.get(role) or {}).get("references") or []),
        })

    results = training.get("results")
    if isinstance(results, list):
        for i, row in enumerate(results):
            if isinstance(row, dict):
                add("semantic", f"training.results[{i}]", " ".join(str(row.get(k, "")) for k in ("filename", "excerpt", "summary", "document_id")), row)
    elif isinstance(results, dict) and results:
        add("semantic", "training.results", str(results.get("summary") or results))
    author = training.get("author_workflow")
    if isinstance(author, dict) and author:
        add("procedural", "training.author_workflow", str(author))
    historic = training.get("historical_incidents")
    matches = historic.get("matches") if isinstance(historic, dict) else historic
    if isinstance(matches, list):
        for i, row in enumerate(matches):
            add("episodic", f"training.historical_incidents[{i}]", str(row), row if isinstance(row, dict) else None)
    elif matches:
        add("episodic", "training.historical_incidents", str(matches))
    for key in ("production", "inventory"):
        item = cats.get(key)
        if isinstance(item, dict) and item:
            add("operational", key, str(item))
    return docs


def hybrid_retrieve(query: str, fact_packet: dict, *, transformer: TlantepahticMemoryTransformer | None = None, top_k: int = 8, encoder=None, principal=None) -> dict:
    # Learned inference must pass the authenticated packet contract first.
    if encoder is not None:
        if principal is None:
            raise ValueError("authenticated_principal_required")
        fact_packet = validate_fact_packet(principal, fact_packet)
    docs = packet_documents(fact_packet)
    if not docs:
        return {
            "ok": True,
            "read_only": True,
            "additional_reads": False,
            "provider_called": False,
            "openai_embeddings": False,
            "count": 0,
            "results": [],
            "rerank": "weights_unavailable" if not transformer or transformer.weights is None else "none",
        }
    texts = [d["text"] for d in docs]
    lexical = BM25Index(texts).scores(query)
    if encoder is None:
        dense = HashedNgramEncoder().encode([query] + texts)
        qv, dv = dense[0], dense[1:]
        encoder_name, neural = HashedNgramEncoder.name, False
    else:
        qv, dv = encoder.encode_queries([query])[0], encoder.encode_documents(texts)
        if len(dv) != len(texts) or any(len(row) != encoder.dim for row in [qv] + dv):
            raise ValueError("invalid_embedding_dimensions")
        if not all(math.isfinite(v) for row in [qv] + dv for v in row):
            raise ValueError("invalid_embedding_values")
        encoder_name, neural = encoder.name, bool(encoder.neural)
    vector_scores = [sum(a * b for a, b in zip(qv, row)) for row in dv]
    fused = rrf([[i for i in _order(lexical) if lexical[i] > 0], _order(vector_scores)])
    order = _order(fused)
    rerank_status = "weights_unavailable"
    if transformer is not None and transformer.weights is not None:
        attention_scores = transformer.query_key_scores(query, texts)
        fused = rrf([order, _order(attention_scores)])
        order = _order(fused)
        rerank_status = "trained_qk_memory_attention_v1"
    selected = []
    for idx in order[:top_k]:
        item = dict(docs[idx])
        item["hybrid_score"] = fused[idx]
        item["lexical_score"] = lexical[idx]
        item["vector_score"] = vector_scores[idx]
        selected.append(item)
    return {
        "ok": True,
        "read_only": True,
        "additional_reads": False,
        "provider_called": False,
        "openai_embeddings": False,
        "encoder": encoder_name,
        "neural_embeddings": neural,
        "rerank": rerank_status,
        "count": len(selected),
        "results": selected,
    }


class PgvectorStore:
    """Explicit opt-in adapter. Never issues CREATE EXTENSION. Disabled by default."""

    def __init__(self, execute: Callable | None = None, enabled: bool = False):
        self.execute = execute
        self.enabled = enabled

    def search(self, laboratory_id: str, embedding: Sequence[float], limit: int = 8) -> dict:
        if not self.enabled:
            return {"ok": False, "error": "pgvector_not_enabled", "count": 0, "matches": []}
        if self.execute is None:
            return {"ok": False, "error": "pgvector_executor_missing", "count": 0, "matches": []}
        rows = self.execute(
            "SELECT document_id, memory_role, excerpt, embedding <-> %s AS distance "
            "FROM nachgpt_memory_embeddings WHERE laboratory_id = %s "
            "ORDER BY embedding <-> %s LIMIT %s",
            (list(embedding), laboratory_id, list(embedding), limit),
        )
        return {"ok": True, "count": len(rows), "matches": rows, "read_only": True}
