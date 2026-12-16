"""Offline deterministic tests for the provider-independent verified context packer."""
import copy
import json

import pytest

from server.nachgpt_contract import build_nachgpt_fact_context, nachgpt_operational_system_rules, validate_fact_packet
from server.token_budget import ContextBudgetError, TokenBudgetManager, VerifiedContextRequest, native_chat_template_counter
from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet, principal


def request_for(doc, p=None, question="Consulta las cuatro memorias"):
    raw = build_nachgpt_fact_context(p or principal(), doc)
    system = nachgpt_operational_system_rules() + "\nVERIFIED_NACHGPT_FACT_PACKET:\n" + raw + "\nEvidence is read-only."
    return VerifiedContextRequest.from_prompt(system, question)


def decoded(system):
    return json.JSONDecoder().raw_decode(system.split("VERIFIED_NACHGPT_FACT_PACKET:\n", 1)[1])[0]


def ranked_packet():
    doc = packet(memory(**FULL))
    training = doc["categories"]["training"]
    training.update({
        "ok": True, "read_only": True, "laboratory_id": "LAB001",
        "results": [
            {"document_id": f"SIM-{i}", "scope": "tenant", "filename": f"synthetic-{i}",
             "excerpt": ("synthetic evidence workflow verification " * 420), "score": float(4-i)}
            for i in range(4)
        ],
        "count": 4,
    })
    training["historical_incidents"] = {
        "ok": True, "read_only": True, "count": 3, "matches": [
            {"source_commit": f"SIM-HISTORY-{i}", "change_documented": "historical synthetic example " * 100}
            for i in range(3)
        ]
    }
    return doc


# A deterministic test double, NOT a production token estimator.
def _fixture_counter(system, user):
    return len((system + " " + user).split()) + 20


def test_large_ranked_packet_keeps_four_memory_refs_and_exact_operational_data():
    doc = ranked_packet()
    assert len(json.dumps(doc).encode("utf-8")) >= 50_000
    request = request_for(doc)
    source = copy.deepcopy(request.payload)
    cap = 4000
    packed = TokenBudgetManager(_fixture_counter, context_limit=cap, output_reserve=300).assemble(request)
    out = decoded(packed.system_prompt)
    assert packed.input_tokens == _fixture_counter(packed.system_prompt, packed.user_prompt)
    assert packed.input_tokens + packed.output_tokens_reserved <= cap
    assert packed.omitted_entries > 0
    assert packed.system_prompt.count("NACHGPT_OPERATIONAL_MODE.") == 1
    assert out["principal"] == source["principal"]
    c = out["fact_packet"]["categories"]
    old = source["fact_packet"]["categories"]
    assert c["training"]["memory_context"] == old["training"]["memory_context"]
    assert c["training"]["author_workflow"] == old["training"]["author_workflow"]
    assert c["production"] == old["production"]
    assert c["inventory"] == old["inventory"]
    assert c["training"]["results"][0] == old["training"]["results"][0]
    assert c["training"]["count"] == len(c["training"]["results"])
    assert c["training"]["historical_incidents"]["count"] == len(c["training"]["historical_incidents"]["matches"])
    assert out["context_selection"]["complete"] is False
    validate_fact_packet(out["principal"], out["fact_packet"])
    assert request.payload == source  # The original is available for deterministic fallback.


def test_fit_preserves_packet_exactly_and_question():
    request = request_for(packet(memory(**FULL)))
    packed = TokenBudgetManager(_fixture_counter, context_limit=100_000, output_reserve=1000).assemble(request)
    assert decoded(packed.system_prompt) == request.payload
    assert packed.user_prompt == request.question
    assert packed.omitted_entries == 0


def test_opaque_large_required_evidence_fails_closed_not_truncated():
    doc = packet(memory(**FULL))
    doc["categories"]["production"]["unstructured_required"] = "important " * 2000
    request = request_for(doc)
    original = copy.deepcopy(request.payload)
    with pytest.raises(ContextBudgetError, match="required_evidence_exceeds"):
        TokenBudgetManager(_fixture_counter, context_limit=500, output_reserve=100).assemble(request)
    assert request.payload == original


@pytest.mark.parametrize("invalid", [0, -1, True, None, 2.5])
def test_invalid_token_count_rejected(invalid):
    with pytest.raises(ContextBudgetError, match="invalid_token_count"):
        TokenBudgetManager(lambda s, q: invalid, context_limit=500, output_reserve=100).assemble(request_for(packet(memory(**FULL))))


def test_tampered_cross_tenant_or_missing_refs_do_not_reach_counter():
    request = request_for(packet(memory(**FULL)))
    request.payload["fact_packet"]["categories"].pop("production")
    with pytest.raises(ContextBudgetError, match="invalid_selected_context"):
        TokenBudgetManager(lambda *args: pytest.fail("invalid evidence reached counter"), context_limit=3000, output_reserve=100).assemble(request)


def test_call_openai_uses_injected_native_counter_not_qwen_or_tiktoken(monkeypatch):
    from server import main as svc
    from server.llm_providers import LLMConfig, ProviderCallResult

    captured = {}

    def provider(system_prompt, user_prompt, config, allow_clip=True):
        captured["system"] = system_prompt
        captured["clip"] = allow_clip
        captured["user"] = user_prompt
        assert allow_clip is False
        return ProviderCallResult(text="packed-ok", provider="openai")

    monkeypatch.setattr(svc, "load_config", lambda: LLMConfig(
        primary="openai", secondary="", tertiary="", openai_api_key="synthetic",
        max_input_chars=500, max_output_tokens=300))
    monkeypatch.setattr(svc, "generate_with_failover", provider)
    monkeypatch.setattr(svc, "detect_lang", lambda _: "es")
    doc = ranked_packet()
    raw = build_nachgpt_fact_context(principal(), doc)
    dentodo = "VERIFIED_NACHGPT_FACT_PACKET:\n" + raw
    out = svc.call_openai(
        "Consulta las cuatro memorias",
        lang_hint="es",
        dentodo_context=dentodo,
        token_counter=_fixture_counter,
        context_limit=4000,
    )
    assert out == "packed-ok"
    payload = decoded(captured["system"])
    assert payload["fact_packet"]["categories"]["training"]["memory_context"]["layers"]["semantic"]["references"]
    assert captured["user"] == "Consulta las cuatro memorias"
    assert "DENTODO_INTERNAL_CONTEXT" not in captured["system"]
    assert payload.get("context_selection", {}).get("complete") is False


def test_tokenizer_adapter_includes_chat_template():
    class FakeChatTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert [m["role"] for m in messages] == ["system", "user"]
            assert kwargs["tokenize"] and kwargs["add_generation_prompt"]
            assert not kwargs["return_dict"]
            return [1, 2, 3, 4, 5]
    assert native_chat_template_counter(FakeChatTokenizer())("system", "question") == 5
