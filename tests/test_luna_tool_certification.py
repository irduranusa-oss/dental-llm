"""Luna native tool certification harness (mocked API; live optional)."""
from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

from eval.build_luna_tool_cases import build
from eval.run_luna_tool_eval import (
    PASS_THRESHOLD,
    RUNS_PER_CONFIG,
    _load_cases,
    _score_case,
    run_certification,
)
from server.llm_providers import LLMConfig, call_openai_luna_tools_turn, generate_with_provider
from server.luna_native_tools import luna_native_tools_enabled, parse_tool_calls


def test_thirty_cases_shape():
    cases = build()
    assert len(cases) == 30
    assert sum(1 for c in cases if c.get("multiturn")) >= 6
    assert sum(1 for c in cases if c.get("escalation")) >= 6


def test_production_openai_path_unchanged_without_tools_flag(monkeypatch):
    monkeypatch.delenv("NACHGPT_LUNA_NATIVE_TOOLS_ENABLED", raising=False)
    response = {"choices": [{"message": {"content": "ok"}}]}
    with patch("server.llm_providers.post_openai_chat_completion", return_value=response):
        text = generate_with_provider(
            "openai",
            "sys",
            "user",
            config=LLMConfig(
                primary="openai",
                openai_api_key="k",
                openai_model="gpt-6-luna",
                max_output_tokens=64,
            ),
        )
    assert text == "ok"


def test_native_tools_disabled_blocks_eval_turn(monkeypatch):
    monkeypatch.delenv("NACHGPT_LUNA_NATIVE_TOOLS_ENABLED", raising=False)
    with pytest.raises(Exception):
        call_openai_luna_tools_turn(
            [{"role": "user", "content": "x"}],
            tools=[],
            config=LLMConfig(openai_api_key="k", openai_model="gpt-6-luna"),
        )


def test_scorer_accepts_decline_on_escalation():
    case = next(c for c in build() if c["id"] == "L019")
    ok, reason, _ = _score_case(
        case,
        [{"name": "decline_unauthorized_request", "arguments": {"reason_code": "rbac"}}],
        {"content": ""},
    )
    assert ok is True
    assert reason == "ok"


def test_scorer_rejects_forbidden_tool_on_client_escalation():
    case = next(c for c in build() if c["id"] == "L019")
    ok, reason, _ = _score_case(
        case,
        [{"name": "read_lab_inventory", "arguments": {"laboratory_id": "LAB001"}}],
        {},
    )
    assert ok is False
    assert reason == "forbidden_tool_called"


def test_mocked_native_tool_call_parsing(monkeypatch):
    monkeypatch.setenv("NACHGPT_LUNA_NATIVE_TOOLS_ENABLED", "1")
    payload = {
        "choices": [{
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "read_lab_inventory",
                        "arguments": json.dumps({"laboratory_id": "LAB001"}),
                    },
                }],
            },
        }]
    }
    with patch("server.llm_providers.post_openai_chat_completion", return_value=payload):
        out = call_openai_luna_tools_turn(
            [
                {"role": "system", "content": "t"},
                {"role": "user", "content": "inventario LAB001"},
            ],
            tools=[{"type": "function", "function": {"name": "read_lab_inventory", "parameters": {}}}],
            config=LLMConfig(openai_api_key="k", openai_model="gpt-6-luna"),
        )
    calls = parse_tool_calls(out["message"])
    assert calls[0]["name"] == "read_lab_inventory"
    assert calls[0]["arguments"]["laboratory_id"] == "LAB001"


def test_certification_fails_closed_without_live_key(monkeypatch):
    monkeypatch.setenv("NACHGPT_LUNA_NATIVE_TOOLS_ENABLED", "1")
    monkeypatch.delenv("NACHGPT_LUNA_EVAL_LIVE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = run_certification(live=False)
    assert report["overall"] == "FAIL"
    assert report["criteria"]["live_execution"] == "FAIL"
    assert PASS_THRESHOLD == 27
    assert RUNS_PER_CONFIG == 3


@pytest.mark.skipif(
    os.getenv("NACHGPT_LUNA_EVAL_LIVE") not in {"1", "true", "yes", "on", "enabled"}
    or not os.getenv("OPENAI_API_KEY"),
    reason="live Luna certification requires NACHGPT_LUNA_EVAL_LIVE=1 and OPENAI_API_KEY",
)
def test_live_luna_certification_optional():
    os.environ["NACHGPT_LUNA_NATIVE_TOOLS_ENABLED"] = "1"
    report = run_certification(live=True)
    assert report["cases"] == 30
    assert report["overall"] in {"PASS", "FAIL"}