"""A stranger can use the widget and cannot empty the wallet; the server of NACHGPT has no limit."""
import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from server import main, public_limit


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("NACHGPT_GATEWAY_TOKEN", "synthetic-gateway")
    monkeypatch.delenv("META_APP_SECRET", raising=False)
    public_limit.reset()
    asked = []
    monkeypatch.setattr(main, "generate_answer", lambda q, lang, **k: asked.append((q, k)) or "respuesta")
    with TestClient(main.app) as c:
        c.asked = asked
        yield c
    public_limit.reset()


ME = {"X-NACHGPT-Gateway-Token": "synthetic-gateway"}


def _ask(client, ip="1.1.1.1", q="¿qué es zirconia?", **more):
    return client.post("/chat", json={"pregunta": q, "idioma": "es", **more}, headers={"X-Real-IP": ip})


def test_a_stranger_has_a_limit_by_minute_and_others_go_on(client):
    assert [_ask(client).status_code for _ in range(9)] == [200] * 8 + [429]
    assert _ask(client).headers["Retry-After"] == "60" and _ask(client, ip="2.2.2.2").status_code == 200


def test_writing_another_forwarded_address_does_not_help(client):
    codes = [client.post("/chat", json={"pregunta": "hola"}, headers={"X-Real-IP": "1.1.1.1", "X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(9)]
    assert codes[-1] == 429


def test_all_strangers_together_have_a_limit_by_day(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_CHAT_ALL_PER_DAY", "3")
    assert [_ask(client, ip=f"3.3.3.{i}").status_code for i in range(5)] == [200, 200, 200, 429, 429]


def test_the_server_has_no_limit_and_a_wrong_key_is_a_stranger(client):
    assert {client.post("/chat", json={"pregunta": "hola"}, headers=ME).status_code for _ in range(30)} == {200}
    assert [client.post("/chat", json={"pregunta": "hola"}, headers={"X-NACHGPT-Gateway-Token": "otra", "X-Real-IP": "4.4.4.4"}).status_code for _ in range(9)][-1] == 429


def test_only_the_server_sends_context_and_it_leaves_no_history(client):
    before = len(main.HISTORY_LOG)
    client.post("/chat", json={"pregunta": "a", "dentodo_context": "hechos", "attachment_context": "archivo"}, headers=ME)
    assert client.asked[-1][1] == {"dentodo_context": "hechos", "attachment_context": "archivo"} and len(main.HISTORY_LOG) == before
    _ask(client, dentodo_context="inventado", attachment_context="inventado")
    assert client.asked[-1][1] == {"dentodo_context": "", "attachment_context": ""}


def test_a_very_long_question_of_a_stranger_is_refused(client):
    assert _ask(client, q="a" * 2001).status_code == 413 and client.post("/chat", json={"pregunta": "a" * 2001}, headers=ME).status_code == 200


def test_the_day_passes(monkeypatch):
    public_limit.reset()
    monkeypatch.setenv("PUBLIC_CHAT_PER_DAY", "2")
    assert [public_limit.allow("x", now=t) > 0 for t in (0, 100, 200, 86500)] == [False, False, True, False]
    public_limit.reset()


def _message(text="hola"):
    return json.dumps({"entry": [{"changes": [{"value": {"messages": [{"from": "15550100", "type": "text", "text": {"body": text}}]}}]}]}).encode()


def test_whatsapp_logs_no_message_nor_number_and_has_a_limit(client, monkeypatch, capsys):
    monkeypatch.setattr(main, "wa_send_text", lambda *a: {"ok": True})
    monkeypatch.setattr(main, "send_ticket_to_sheet", lambda *a, **k: {"ok": True})
    got = [client.post("/webhook", content=_message("mi secreto")).json()["status"] for _ in range(9)]
    out = capsys.readouterr().out
    assert got == ["ok_text"] * 8 + ["limited"] and "mi secreto" not in out and "15550100" not in out


def test_with_the_key_of_the_application_a_message_without_signature_does_not_enter(client, monkeypatch):
    monkeypatch.setattr(main, "wa_send_text", lambda *a: {"ok": True})
    monkeypatch.setattr(main, "send_ticket_to_sheet", lambda *a, **k: {"ok": True})
    monkeypatch.setenv("META_APP_SECRET", "synthetic")
    good = "sha256=" + hmac.new(b"synthetic", _message(), hashlib.sha256).hexdigest()
    assert client.post("/webhook", content=_message()).status_code == 403
    assert client.post("/webhook", content=_message(), headers={"X-Hub-Signature-256": good}).json()["status"] == "ok_text"
