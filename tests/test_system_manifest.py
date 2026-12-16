from server.system_manifest import SCHEMA, TRACKED_MODULES, build_manifest, file_digest
from server import main as svc


def test_manifest_hashes_match_files_and_does_not_claim_live_health():
    doc = build_manifest()
    assert doc["schema"] == SCHEMA
    assert doc["product"]["production_infrastructure"] == "railway"
    assert doc["memory_roles"] == ["semantic", "procedural", "episodic", "operational"]
    for rel in TRACKED_MODULES:
        assert doc["modules"][rel]["sha256"] == file_digest(rel)
    assert doc["capabilities"]["live_module_health"]["status"] == "not_established"
    assert doc["capabilities"]["gmail_processor"]["status"] == "out_of_scope_untouched"
    assert doc["capabilities"]["tlantepahtic_transformer"]["execution_authorized"] is False
    assert doc["capabilities"]["tlantepahtic_transformer"]["weights"] == "unavailable"
    assert doc["constraints"]["qwen_tokenizer_as_gpt6_luna_counter"] == "forbidden"
    assert doc["constraints"]["private_memory_to_extra_openai_endpoints"] == "forbidden"


def test_self_knowledge_endpoint_matches_builder():
    assert svc.system_self_knowledge() == build_manifest()
    neural = svc.system_neural_engine()
    assert neural["connected"] is False
    assert neural["in_default_failover"] is False
    assert neural["independence"]["gpu_authorized"] is False
