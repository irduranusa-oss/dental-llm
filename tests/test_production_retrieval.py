import json
from server import production_retrieval as r
from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet, principal

def test_rank_hints_are_only_paths_and_original_unchanged(monkeypatch):
    class Encoder:
        neural = True
        name = "test"
        dim = 2
        def encode_queries(self, texts): return [[1.0, 0.0]]
        def encode_documents(self, texts): return [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(r, "_encoder", Encoder())
    p = packet(memory(**FULL))
    before = json.dumps(p, sort_keys=True)
    hint = r.rank_verified_packet("zirconia", principal(), p)
    assert hint.startswith(r.HINT_MARKER)
    assert all(set(row) == {"role", "path"} for row in json.loads(hint[len(r.HINT_MARKER):]))
    assert json.dumps(p, sort_keys=True) == before

def test_unavailable_model_keeps_original_packet(monkeypatch):
    monkeypatch.setattr(r, "_encoder", None)
    def unavailable(*args, **kwargs): raise RuntimeError("no model")
    monkeypatch.setattr(r, "LocalE5Encoder", unavailable)
    assert r.rank_verified_packet("zirconia", principal(), packet(memory(**FULL))) == ""
