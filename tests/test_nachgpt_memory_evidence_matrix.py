"""Synthetic four-memory-role evidence matrix for validate_fact_packet.

Deterministic fixtures only: no records, credentials, weights, network or providers.
"""
import copy

import pytest

from server.nachgpt_contract import NachGPTContractError, validate_fact_packet

LAB = "LAB001"


def principal(role="SUPER_ADMIN", caps=("training", "production", "inventory", "employee_activity", "global_labs")):
    return {"role": role, "user_id": "SIM-" + role, "display_name": "Simulation",
            "laboratory_id": LAB, "capabilities": list(caps)}


def memory(**refs):
    layers = {}
    for role in ("semantic", "procedural", "episodic", "operational"):
        r = list(refs.get(role, []))
        layers[role] = {"status": "packet_evidence_present" if r else "not_established", "references": r}
    return {
        "schema": "tlantepahtic-four-memory-context-v1",
        "scope": "authenticated_owner_home_lab", "read_only": True, "layers": layers,
        "metadata_only": True, "additional_reads": False, "private_training": False,
        "neural_inference": False, "execution_authorized": False,
        "runtime_memory_health_verified": False,
    }


def packet(mem, **extra):
    categories = {
        "training": {
            "results": {"summary": "SIM-RESULT"},
            "author_workflow": {"step": "SIM-STEP"},
            "historical_incidents": [{"id": "SIM-INC"}],
            "memory_context": mem,
        },
        "production": {"pending": 1},
        "inventory": {"items": 2},
        "employee_activity": {"events": 3},
    }
    categories.update(extra)
    return {"verified": True, "read_only": True, "laboratory_id": LAB, "target_laboratory_id": LAB,
            "scope": "LAB", "categories": categories, "sources": ["synthetic_verified_fixture"]}


FULL = dict(semantic=["training.results"], procedural=["training.author_workflow"],
            episodic=["training.historical_incidents"], operational=["production", "inventory"])


def test_four_roles_with_packet_evidence_validate():
    out = validate_fact_packet(principal(), packet(memory(**FULL)))
    assert out["categories"]["training"]["memory_context"]["layers"]["operational"]["references"] == ["production", "inventory"]


def test_all_roles_not_established_validate_without_references():
    assert validate_fact_packet(principal(), packet(memory()))["verified"] is True


@pytest.mark.parametrize("role,ref", [
    ("semantic", "training.author_workflow"),
    ("procedural", "training.results"),
    ("episodic", "production"),
    ("operational", "training.results"),
])
def test_reference_outside_role_vocabulary_is_rejected(role, ref):
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(memory(**{role: [ref]})))


@pytest.mark.parametrize("mutate", [
    lambda c: c["training"].pop("results"),
    lambda c: c["training"].__setitem__("results", {}),
    lambda c: c.pop("production"),
    lambda c: c.__setitem__("production", {"ok": False, "pending": 1}),
    lambda c: c.__setitem__("inventory", {"error": "SIM-ERR"}),
])
def test_reference_without_valid_packet_evidence_is_rejected(mutate):
    doc = packet(memory(semantic=["training.results"], operational=["production", "inventory"]))
    mutate(doc["categories"])
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), doc)


def test_status_must_match_references():
    mem = memory(**FULL)
    mem["layers"]["semantic"]["status"] = "not_established"
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(mem))
    mem = memory(**FULL)
    mem["layers"]["operational"]["references"].append("production")
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(mem))


@pytest.mark.parametrize("key,value", [
    ("read_only", False), ("additional_reads", True), ("execution_authorized", True),
    ("scope", "global"), ("runtime_memory_health_verified", True),
])
def test_unsafe_memory_flags_are_rejected(key, value):
    mem = memory(**FULL)
    mem[key] = value
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(mem))


def test_missing_or_extra_memory_role_is_rejected():
    mem = memory(**FULL)
    del mem["layers"]["episodic"]
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(mem))
    mem = memory(**FULL)
    mem["layers"]["unknown"] = copy.deepcopy(mem["layers"]["semantic"])
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), packet(mem))


@pytest.mark.parametrize("role,caps,error", [
    ("CEO", ("training", "production", "inventory", "employee_activity"), "owner_private_context_denied"),
    ("SUPER_ADMIN", ("production", "inventory", "employee_activity", "global_labs"), "forbidden_fact_categories:training"),
])
def test_memory_context_denied_outside_owner_training_scope(role, caps, error):
    with pytest.raises(NachGPTContractError, match=error):
        validate_fact_packet(principal(role, caps), packet(memory(**FULL)))
