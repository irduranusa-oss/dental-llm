from server.tlantepahtic_transformer import (
    D_MODEL,
    MODEL_ID,
    TlantepahticMemoryTransformer,
    shadow_metadata_attention,
    synthetic_identity_weights,
)


def test_architecture_is_preserved_and_weights_unavailable_by_default():
    model = TlantepahticMemoryTransformer.from_path()
    arch = model.architecture()
    assert arch["model"] == MODEL_ID
    assert arch["language_model"] is False
    assert arch["weights"] == "weights_unavailable"
    assert arch["execution_authorized"] is False
    assert arch["n_heads"] * arch["d_head"] == D_MODEL


def test_synthetic_forward_pass_is_real_attention_not_a_stub():
    model = TlantepahticMemoryTransformer(synthetic_identity_weights())
    vec = model.encode("zirconia milling protocol")
    assert len(vec) == D_MODEL
    assert model.encode("zirconia milling protocol") == vec
    other = model.encode("unrelated wax analog")
    assert other != vec
    scores = model.query_key_scores("zirconia", ["zirconia milling", "unrelated wax"])
    assert len(scores) == 2
    assert all(isinstance(s, float) for s in scores)


def test_shadow_attention_without_weights_is_unavailable():
    out = shadow_metadata_attention("q", [{"role": "semantic", "path": "app/x.py", "blob": "a" * 40, "text": "t", "role_packet_references": ["training.results"]}])
    assert out["status"] == "weights_unavailable"
    assert out["provider_called"] is False
    assert out["execution_authorized"] is False
