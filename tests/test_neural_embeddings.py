from pathlib import Path
import hashlib
import os

import pytest

from server.neural_embeddings import LocalE5Encoder, NeuralEmbeddingError, verify_artifact
from server.memory_retrieval import hybrid_retrieve, packet_documents
from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet, principal


def test_artifact_verification(tmp_path):
    p = tmp_path / "artifact"
    with pytest.raises(NeuralEmbeddingError, match="missing"):
        verify_artifact(p, "0" * 64)
    p.write_bytes(b"synthetic")
    verify_artifact(p, hashlib.sha256(b"synthetic").hexdigest())
    with pytest.raises(NeuralEmbeddingError, match="digest_mismatch"):
        verify_artifact(p, "0" * 64)


def test_unreferenced_roles_are_not_ranked():
    doc = packet(memory(semantic=["training.results"]))
    assert {d["role"] for d in packet_documents(doc)} == {"semantic"}


def test_neural_path_requires_auth_before_encoder_access():
    doc = packet(memory(**FULL))
    with pytest.raises(ValueError, match="authenticated_principal"):
        hybrid_retrieve("test", doc, encoder=object())
    doc["verified"] = False
    with pytest.raises(ValueError):
        hybrid_retrieve("test", doc, encoder=object(), principal=principal())


@pytest.mark.skipif(not os.getenv("TLANTE_E5_MODEL_DIR"), reason="pinned public artifact not provisioned; no network in CI")
def test_actual_pinned_model_cross_language():
    enc = LocalE5Encoder(os.environ["TLANTE_E5_MODEL_DIR"])
    doc = packet(memory(**FULL))
    doc["categories"]["training"]["results"] = [
        {"document_id":"Z", "excerpt":"Zirconia milling toolpath and sintering workflow", "score":1.0},
        {"document_id":"X", "excerpt":"Employee vacation schedule and payroll", "score":1.0},
    ]
    out = hybrid_retrieve("protocolo de fresado y sinterizado de zirconia", doc, encoder=enc, principal=principal())
    assert out["neural_embeddings"] is True
    assert out["results"][0]["document_id"] == "Z"
    assert out["additional_reads"] is False and out["provider_called"] is False
    q = enc.encode_queries(["restauracion dental"])[0]
    assert len(q) == 384 and sum(v*v for v in q) == pytest.approx(1.0, abs=1e-5)
