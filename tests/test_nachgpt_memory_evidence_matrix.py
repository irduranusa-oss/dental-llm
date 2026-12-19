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


_OVERLAY_FIXTURE = {'schema': 'tlantepahtic-cognitive-memory-eight-v1',
 'roles': {'working': {'contract': 'durable_session_snapshot',
                       'status': 'documented_not_verified',
                       'stage_hooks': ['ingest', 'route']},
           'semantic': {'contract': 'four_memory_semantic',
                        'status': 'documented_not_verified',
                        'stage_hooks': ['retrieve']},
           'episodic': {'contract': 'four_memory_episodic',
                        'status': 'documented_not_verified',
                        'stage_hooks': ['retrieve', 'supervise', 'persist_candidate']},
           'procedural': {'contract': 'four_memory_procedural',
                          'status': 'documented_not_verified',
                          'stage_hooks': ['authorize']},
           'retrieval': {'contract': 'unified_search_delegate',
                         'status': 'documented_not_verified',
                         'stage_hooks': ['retrieve']},
           'parametric': {'contract': 'checkpoint_registry_only',
                          'status': 'documented_not_verified',
                          'stage_hooks': ['persist_candidate']},
           'prospective': {'contract': 'durable_intentions',
                           'status': 'documented_not_verified',
                           'stage_hooks': ['supervise', 'authorize']},
           'operational': {'contract': 'four_memory_operational',
                           'status': 'documented_not_verified',
                           'stage_hooks': ['ingest', 'retrieve', 'supervise']}},
 'stages': [{'stage': 'ingest', 'roles': ['working', 'operational']},
            {'stage': 'retrieve', 'roles': ['semantic', 'episodic', 'retrieval', 'operational']},
            {'stage': 'route', 'roles': ['working']},
            {'stage': 'supervise', 'roles': ['episodic', 'prospective', 'operational']},
            {'stage': 'authorize', 'roles': ['procedural', 'prospective']},
            {'stage': 'persist_candidate', 'roles': ['episodic', 'parametric']}],
 'four_contracts_preserved': ['episodic', 'semantic', 'procedural', 'operational'],
 'metadata_only': True,
 'runtime_memory_health_verified': False,
 'automatic_learning': False,
 'execution_authorized': False}


def test_cognitive_overlay_sender_contract():
    overlay = copy.deepcopy(_OVERLAY_FIXTURE)
    mem = memory(**FULL)
    for role in overlay["four_contracts_preserved"]:
        overlay["roles"][role]["status"] = "packet_evidence_present"
    overlay["roles"]["retrieval"]["status"] = "canonical_packet_evidence_available"
    mem["cognitive_overlay"] = overlay
    assert validate_fact_packet(principal(), packet(mem))["verified"] is True
    for change in (
        lambda o: o.__setitem__("automatic_learning", True),
        lambda o: o["roles"]["working"].__setitem__("status", "packet_evidence_present"),
        lambda o: o["roles"]["retrieval"].__setitem__("contract", "arbitrary new data"),
        lambda o: o.__setitem__("execution_authorized", 0),
    ):
        bad = copy.deepcopy(mem)
        change(bad["cognitive_overlay"])
        with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
            validate_fact_packet(principal(), packet(bad))
    doc = packet(mem)
    doc["categories"]["inventory"]["cognitive_overlay"] = overlay
    with pytest.raises(NachGPTContractError, match="owner_private_context_denied"):
        validate_fact_packet(principal(), doc)

def test_identity_overlay_and_memory_reach_language_provider(monkeypatch):
    import json
    from server.llm_providers import ProviderCallResult
    from server import main as svc

    mem = memory(**FULL)
    mem["cognitive_overlay"] = copy.deepcopy(_OVERLAY_FIXTURE)
    for role in mem["cognitive_overlay"]["four_contracts_preserved"]:
        mem["cognitive_overlay"]["roles"][role]["status"] = "packet_evidence_present"
    mem["cognitive_overlay"]["roles"]["retrieval"]["status"] = "canonical_packet_evidence_available"
    mem["cognitive_overlay"]["human_memory_functions"] = _human_functions(mem["layers"])
    doc = packet(mem)
    identity_overlay = copy.deepcopy(_OVERLAY_FIXTURE)
    identity_overlay["human_memory_functions"] = _human_functions({})
    doc["categories"]["training"]["assistant_identity"] = {
        "cognitive_memory_overlay": identity_overlay
    }
    calls = []
    def provider(system_prompt, user_prompt, config, allow_clip=True):
        raw = system_prompt.split("VERIFIED_NACHGPT_FACT_PACKET:", 1)[1].lstrip()
        fact, _ = json.JSONDecoder().raw_decode(raw)
        training = fact["fact_packet"]["categories"]["training"]
        assert training["memory_context"] == mem
        assert training["assistant_identity"]["cognitive_memory_overlay"] == identity_overlay
        assert "cognitive coordinator" in system_prompt
        calls.append(True)
        return ProviderCallResult(text="Contexto cognitivo recibido.", provider="openai")
    monkeypatch.setattr(svc, "detect_lang", lambda _: "es")
    response = _memory_endpoint(monkeypatch, doc, 22000, provider)
    assert calls == [True] and response["verified_fact_packet"]
    doc["categories"]["training"]["assistant_identity"]["cognitive_memory_overlay"]["execution_authorized"] = True
    with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
        validate_fact_packet(principal(), doc)


def _human_functions(layers):
    roles = {
        "sensory": [], "short_term": [], "working": [],
        "long_term": ["semantic", "episodic", "procedural", "operational"],
        "episodic": ["episodic"], "procedural": ["procedural"],
        "priming": [], "prospective": [], "autobiographical": [], "spatial": [],
    }
    return {"schema": "tlantepahtic-human-memory-functions-v1",
            "roles": {k: {"canonical_roles": v, "status": "packet_evidence_present"
                       if any(layers.get(r, {}).get("status") == "packet_evidence_present" for r in v)
                       else "bound_not_runtime_verified"} for k, v in roles.items()},
            "execution_authorized": False, "automatic_learning": False}


def test_ten_memory_functions_backward_compatible_and_fail_closed():
    mem = memory(**FULL)
    overlay = copy.deepcopy(_OVERLAY_FIXTURE)
    for role in overlay["four_contracts_preserved"]:
        overlay["roles"][role]["status"] = "packet_evidence_present"
    overlay["roles"]["retrieval"]["status"] = "canonical_packet_evidence_available"
    mem["cognitive_overlay"] = overlay
    assert validate_fact_packet(principal(), packet(mem))["verified"] is True
    overlay["human_memory_functions"] = _human_functions(mem["layers"])
    assert validate_fact_packet(principal(), packet(mem))["verified"] is True
    for change in (
        lambda h: h.update(execution_authorized=True),
        lambda h: h.update(automatic_learning=True),
        lambda h: h["roles"]["sensory"].update(status="packet_evidence_present"),
        lambda h: h["roles"]["working"].update(raw_text="private"),
        lambda h: h["roles"]["priming"].update(canonical_roles=["operational"]),
        lambda h: h["roles"].pop("spatial"),
    ):
        bad = copy.deepcopy(mem)
        change(bad["cognitive_overlay"]["human_memory_functions"])
        with pytest.raises(NachGPTContractError, match="memory_context_invalid"):
            validate_fact_packet(principal(), packet(bad))
    doc = packet(mem)
    doc["categories"]["inventory"]["human_memory_functions"] = overlay["human_memory_functions"]
    with pytest.raises(NachGPTContractError, match="owner_private_context_denied"):
        validate_fact_packet(principal(), doc)
    doc = packet(mem)
    identity = copy.deepcopy(_OVERLAY_FIXTURE)
    identity["human_memory_functions"] = _human_functions({})
    doc["categories"]["training"]["assistant_identity"] = {"cognitive_memory_overlay": identity}
    assert validate_fact_packet(principal(), doc)["verified"] is True
