from server.memory_retrieval import HashedNgramEncoder, PgvectorStore, hybrid_retrieve, packet_documents
from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet


def test_hybrid_retrieval_stays_inside_packet_and_skips_openai():
    doc = packet(memory(**FULL))
    doc["categories"]["training"]["results"] = [
        {"document_id": "SIM-A", "filename": "zirconia.txt", "excerpt": "zirconia milling protocol", "score": 4.0},
        {"document_id": "SIM-B", "filename": "wax.txt", "excerpt": "wax-up analog", "score": 1.0},
    ]
    out = hybrid_retrieve("zirconia milling", doc)
    assert out["ok"] is True
    assert out["additional_reads"] is False
    assert out["openai_embeddings"] is False
    assert out["provider_called"] is False
    assert out["count"] >= 1
    assert out["encoder"] == HashedNgramEncoder.name
    assert out["rerank"] == "weights_unavailable"
    ids = {row["document_id"] for row in packet_documents(doc)}
    assert "SIM-A" in ids
    assert {row["document_id"] for row in out["results"]} <= ids


def test_pgvector_adapter_is_inert_by_default():
    calls = []

    def execute(*args):
        calls.append(args)
        return [{"document_id": "x"}]

    store = PgvectorStore(execute=execute, enabled=False)
    out = store.search("LAB001", [0.0] * 64)
    assert out["error"] == "pgvector_not_enabled"
    assert calls == []
