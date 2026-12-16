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

def _memory_endpoint(monkeypatch, doc, max_chars, fake_provider):
    import asyncio
    from types import SimpleNamespace
    from server import main as svc
    from server.llm_providers import LLMConfig

    monkeypatch.setenv("NACHGPT_GATEWAY_TOKEN", "synthetic-test-token")
    monkeypatch.setattr(svc, "load_config", lambda: LLMConfig(
        primary="openai", secondary="", tertiary="", openai_api_key="synthetic",
        max_input_chars=max_chars))
    monkeypatch.setattr(svc, "generate_with_failover", fake_provider)
    body = svc.NachGPTChatIn(
        pregunta="Consulta tus memorias sobre NACHGPT", idioma="es",
        principal=principal(), fact_packet=doc)
    request = SimpleNamespace(headers={"X-NACHGPT-Gateway-Token": "synthetic-test-token"})
    return asyncio.run(svc.nachgpt_chat_endpoint(body, request))


def test_all_memory_evidence_reaches_real_provider_boundary(monkeypatch):
    import json
    from server.llm_providers import ProviderCallResult
    from server import main as svc

    captured = []
    def provider(system_prompt, user_prompt, config, allow_clip=True):
        assert allow_clip is False
        captured.append(system_prompt)
        assert len(system_prompt) <= config.max_input_chars
        assert system_prompt.count("NACHGPT_OPERATIONAL_MODE.") == 1
        raw = system_prompt.split("VERIFIED_NACHGPT_FACT_PACKET:", 1)[1].lstrip()
        decoded, _ = json.JSONDecoder().raw_decode(raw)
        assert decoded["fact_packet"]["categories"]["training"]["memory_context"] == memory(**FULL)
        assert decoded["fact_packet"]["categories"]["training"]["results"]["summary"] == "SIM-RESULT"
        assert decoded["fact_packet"]["categories"]["production"]["pending"] == 1
        assert decoded["fact_packet"]["categories"]["training"]["results"]["long_document"] == "X" * 7000
        return ProviderCallResult(text="Se verificaron las referencias de las cuatro memorias.", provider="openai")

    monkeypatch.setattr(svc, "detect_lang", lambda _: "es")
    doc = packet(memory(**FULL))
    doc["categories"]["training"]["results"]["long_document"] = "X" * 7000
    response = _memory_endpoint(monkeypatch, doc, 16000, provider)
    assert len(captured) == 1
    assert response["verified_fact_packet"] is True
    assert "referencias de las cuatro memorias" in response["respuesta"]


def test_oversized_packet_uses_original_evidence_not_truncated_model(monkeypatch):
    calls = []
    def provider(*args, **kwargs):
        calls.append(True)
        raise AssertionError("truncated evidence must not reach provider")
    doc = packet(memory(**FULL))
    doc["categories"]["training"]["results"]["long_document"] = "S" * 20000
    response = _memory_endpoint(monkeypatch, doc, 16000, provider)
    assert not calls
    assert response["verified_fact_packet"] is True
    assert "Semantica: training.results" in response["respuesta"]
    assert "Operativa: production, inventory" in response["respuesta"]
    assert "Generacion neuronal no disponible" in response["respuesta"]


def test_unavailable_provider_does_not_claim_missing_memories(monkeypatch):
    from server import main as svc
    from server.llm_providers import LLMConfig
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setenv("NACHGPT_GATEWAY_TOKEN", "synthetic-test-token")
    monkeypatch.setattr(svc, "load_config", lambda: LLMConfig())
    body = svc.NachGPTChatIn(pregunta="Consulta tus memorias sobre NACHGPT", idioma="es",
                            principal=principal(), fact_packet=packet(memory()))
    result = asyncio.run(svc.nachgpt_chat_endpoint(body, SimpleNamespace(
        headers={"X-NACHGPT-Gateway-Token": "synthetic-test-token"})))
    assert "Semantica: no establecida" in result["respuesta"]
    assert "Generacion neuronal no disponible" in result["respuesta"]


def test_verified_provider_typeerror_fails_closed_without_retry(monkeypatch):
    calls = []

    def provider(system_prompt, user_prompt, config, allow_clip=True):
        calls.append(allow_clip)
        if allow_clip:
            raise AssertionError("authenticated evidence must not enter clipping path")
        raise TypeError("synthetic adapter fault")

    result = _memory_endpoint(monkeypatch, packet(memory(**FULL)), 16000, provider)
    assert calls == [False]
    assert result["verified_fact_packet"] is True
    assert "Generacion neuronal no disponible" in result["respuesta"]
