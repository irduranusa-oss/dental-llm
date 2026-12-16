"""Verifiable TLANTEPAHTIC / NACHGPT self-knowledge.

Hashes installed Python modules. Never reports live health, credentials,
or module execution from a static map. Neural and retrieval capabilities
are declared not_established until a separate runtime probe succeeds.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tlantepahtic-system-manifest-v1"

# Paths relative to the dental-llm repository root.
TRACKED_MODULES = (
    "server/nachgpt_contract.py",
    "server/token_budget.py",
    "server/system_manifest.py",
    "server/memory_retrieval.py",
    "server/neural_embeddings.py",
    "server/tlantepahtic_transformer.py",
    "server/neural_engine.py",
    "server/provider_independence.py",
    "server/llm_providers.py",
    "server/main.py",
)

# Static product facts only. Live Railway/Gmail/portal state is not claimed.
PRODUCT = {
    "assistant_id": "TLANTEPAHTIC",
    "product_id": "NACHGPT",
    "repository": "irduranusa-oss/dental-llm",
    "production_infrastructure": "railway",
    "source_of_truth_branch": "main",
}

MEMORY_ROLES = ("semantic", "procedural", "episodic", "operational")


def file_digest(relative: str) -> str:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict:
    modules = {rel: {"sha256": file_digest(rel), "exists": True} for rel in TRACKED_MODULES}
    return {
        "schema": SCHEMA,
        "product": dict(PRODUCT),
        "memory_roles": list(MEMORY_ROLES),
        "modules": modules,
        "capabilities": {
            "verified_fact_packet": {"status": "verified_in_source", "module": "server/nachgpt_contract.py"},
            "token_budget_manager": {"status": "verified_in_source", "module": "server/token_budget.py"},
            "four_memory_labels": {"status": "verified_in_source", "roles": list(MEMORY_ROLES)},
            "hybrid_retrieval": {
                "status": "interface_present",
                "live_index": "not_established",
                "neural_encoder": "verified_artifact_loader_present_not_activated",
                "additional_reads": False,
                "openai_embeddings": "forbidden",
            },
            "pgvector": {
                "status": "schema_defined_not_enabled",
                "production_extension": "not_established",
            },
            "tlantepahtic_transformer": {
                "status": "architecture_present",
                "model": "trained_qk_memory_attention_v1",
                "weights": "unavailable",
                "execution_authorized": False,
                "shadow_only": True,
            },
            "open_weight_engine": {
                "status": "interface_present_not_connected",
                "vllm": "not_connected",
                "default_failover_member": False,
            },
            "gmail_processor": {"status": "out_of_scope_untouched"},
            "client_portal": {"status": "out_of_scope_untouched"},
            "live_module_health": {"status": "not_established"},
        },
        "constraints": {
            "private_memory_to_extra_openai_endpoints": "forbidden",
            "qwen_tokenizer_as_gpt6_luna_counter": "forbidden",
            "gpu_hire_without_authorization": "forbidden",
            "simulated_capabilities_must_not_be_reported_complete": True,
        },
    }


def manifest_json() -> str:
    return json.dumps(build_manifest(), ensure_ascii=False, sort_keys=True, indent=2)
