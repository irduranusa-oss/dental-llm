from types import SimpleNamespace

from server.llm_providers import load_config
from server.neural_engine import NeuralEngineConfig, NeuralEngineError, OpenWeightEngine, OPEN_WEIGHT_REGISTRY
import pytest


def test_open_weight_registry_is_factual_and_vllm_stays_off_default_failover():
    qwen = next(row for row in OPEN_WEIGHT_REGISTRY if row["id"] == "Qwen/Qwen3.8-27B")
    assert qwen["license"] == "Apache-2.0"
    assert qwen["vllm"] is True
    assert qwen["multimodal"] is True
    cfg = load_config()
    assert "vllm" not in cfg.ordered_providers()
    engine = OpenWeightEngine(NeuralEngineConfig())
    assert engine.connected() is False
    with pytest.raises(NeuralEngineError, match="not_connected"):
        engine.generate("sys", "user")


def test_vllm_compat_client_and_private_context_gate():
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update({"url": url, "json": json, "headers": headers})
        return SimpleNamespace(ok=True, json=lambda: {"choices": [{"message": {"content": "ok-vllm"}}]})

    cfg = NeuralEngineConfig(kind="vllm", base_url="http://127.0.0.1:8000", model="Qwen/Qwen3.8-27B")
    engine = OpenWeightEngine(cfg, http=fake_post)
    assert engine.generate("sys", "user") == "ok-vllm"
    assert captured["url"].endswith("/v1/chat/completions")
    with pytest.raises(NeuralEngineError, match="private_context"):
        engine.generate("sys", "packet", private_context=True)
