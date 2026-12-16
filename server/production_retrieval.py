"""Process-local neural retrieval over authenticated evidence only."""
from pathlib import Path
from threading import Lock
import json
import os

from server.memory_retrieval import hybrid_retrieve, packet_documents
from server.nachgpt_contract import validate_fact_packet
from server.neural_embeddings import LocalE5Encoder, MODEL_REPO, MODEL_REVISION

DEFAULT_DIR = Path(__file__).resolve().parent / "weights" / "e5"
HINT_MARKER = "\nNeural relevance order (advisory; existing packet paths only, not additional evidence): "
_lock = Lock()
_encoder = None
_state = "not_loaded"
_ranked = 0

def status():
    return {"model": MODEL_REPO + "@" + MODEL_REVISION,
            "state": _state, "ranked_requests": _ranked,
            "dimension": 384, "external_calls": False}

def rank_verified_packet(question, principal, packet):
    global _encoder, _state, _ranked
    packet = validate_fact_packet(principal, packet)
    docs = packet_documents(packet)
    # Bound inference cost; preserve the full original evidence on every outcome.
    if not docs or len(docs) > 32 or len(question) > 100_000 or any(
            not d["text"].strip() or len(d["text"]) > 100_000 for d in docs):
        return ""
    if not _lock.acquire(blocking=False):
        return ""
    try:
        if _encoder is None:
            _encoder = LocalE5Encoder(os.environ.get("TLANTE_E5_MODEL_DIR") or DEFAULT_DIR)
        result = hybrid_retrieve(question, packet, principal=principal, encoder=_encoder)
        if result.get("neural_embeddings") is not True:
            return ""
        _state = "ready"
        _ranked += 1
        return HINT_MARKER + json.dumps(
            [{"role": row["role"], "path": row["path"]} for row in result["results"]],
            separators=(",", ":"))
    except Exception:
        _state = "unavailable"
        return ""
    finally:
        _lock.release()
