"""Permanent open-weight neural engine interface.

vLLM-compatible (OpenAI chat schema). Not a member of the production Gemini /
OpenRouter / OpenAI failover chain. Disabled unless VLLM_BASE_URL is set.
Private NACHGPT packets are not sent until allow_private_context is true.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

import requests

ENGINE_VLLM = "vllm"
ENGINE_NONE = "none"

# Facts checked 2026-12-16 against public Hugging Face cards. Not a deploy.
OPEN_WEIGHT_REGISTRY = (
    {
        "id": "Qwen/Qwen3.8-27B",
        "license": "Apache-2.0",
        "type": "vision-language dense 27B",
        "vllm": True,
        "huggingface": True,
        "native_context_tokens": 262144,
        "multimodal": True,
        "notes": "Tokenizer may measure Qwen prompts only, never GPT-6 Luna.",
    },
    {
        "id": "vllm-project/vllm",
        "license": "Apache-2.0",
        "type": "inference engine",
        "openai_compat": True,
        "gpu": "required for the 27B class; not provisioned here",
    },
)


@dataclass(frozen=True)
class NeuralEngineConfig:
    kind: str = ENGINE_NONE
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_seconds: float = 30.0
    allow_private_context: bool = False


def load_engine_config() -> NeuralEngineConfig:
    base = (os.getenv("VLLM_BASE_URL") or "").strip().rstrip("/")
    if not base:
        return NeuralEngineConfig()
    return NeuralEngineConfig(
        kind=ENGINE_VLLM,
        base_url=base,
        model=(os.getenv("VLLM_MODEL") or "").strip(),
        api_key=(os.getenv("VLLM_API_KEY") or "").strip(),
        timeout_seconds=float(os.getenv("VLLM_TIMEOUT_SECONDS") or 30),
        allow_private_context=(os.getenv("VLLM_ALLOW_PRIVATE_CONTEXT") or "").strip() == "1",
    )


class NeuralEngineError(RuntimeError):
    pass


class OpenWeightEngine:
    def __init__(self, config: Optional[NeuralEngineConfig] = None, http: Optional[Callable] = None):
        self.config = config or load_engine_config()
        self.http = http or requests.post

    def connected(self) -> bool:
        return self.config.kind == ENGINE_VLLM and bool(self.config.base_url and self.config.model)

    def public_status(self) -> dict:
        return {
            "kind": self.config.kind,
            "connected": self.connected(),
            "model": self.config.model or None,
            "allow_private_context": self.config.allow_private_context,
            "in_default_failover": False,
            "registry": list(OPEN_WEIGHT_REGISTRY),
        }

    def generate(self, system_prompt: str, user_prompt: str, *, private_context: bool = False) -> str:
        if not self.connected():
            raise NeuralEngineError("open_weight_engine_not_connected")
        if private_context and not self.config.allow_private_context:
            raise NeuralEngineError("private_context_not_authorized_for_open_weight_engine")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = "Bearer " + self.config.api_key
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }
        url = self.config.base_url + "/v1/chat/completions"
        try:
            resp = self.http(url, headers=headers, json=body, timeout=self.config.timeout_seconds)
        except Exception as exc:
            raise NeuralEngineError("open_weight_engine_unreachable") from exc
        if not getattr(resp, "ok", False):
            raise NeuralEngineError("open_weight_engine_http")
        data = resp.json() if callable(getattr(resp, "json", None)) else {}
        try:
            text = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise NeuralEngineError("open_weight_engine_invalid_response") from exc
        if not isinstance(text, str) or not text.strip():
            raise NeuralEngineError("open_weight_engine_empty")
        return text.strip()
