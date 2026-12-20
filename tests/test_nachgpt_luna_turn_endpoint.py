"""Contract test for /nachgpt/luna_turn (no live OpenAI)."""
from fastapi.testclient import TestClient

import server.main as main


def test_luna_turn_disabled_without_flag(monkeypatch):
    monkeypatch.setenv("NACHGPT_GATEWAY_TOKEN", "test-token")
    monkeypatch.delenv("NACHGPT_LUNA_NATIVE_TOOLS_ENABLED", raising=False)
    client = TestClient(main.app)
    response = client.post(
        "/nachgpt/luna_turn",
        json={"messages": [{"role": "user", "content": "hola"}], "principal": {"role": "SUPER_ADMIN"}},
        headers={"X-NACHGPT-Gateway-Token": "test-token"},
    )
    assert response.status_code == 503