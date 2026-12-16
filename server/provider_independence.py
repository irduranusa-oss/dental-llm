"""Progressive OpenAI independence, supervised learning, and research gates.

None of these stages transmit private memories to extra OpenAI endpoints.
Training and GPU jobs refuse to run without explicit authorization.
"""
from __future__ import annotations

import os
from typing import Iterable

STAGES = (
    {
        "id": "1_verified_packet_and_budget",
        "complete_when": "TokenBudgetManager and four-memory contract are on main",
        "openai_required": False,
    },
    {
        "id": "2_local_hybrid_retrieval",
        "complete_when": "BM25 + hashed encoder rank packet evidence without embeddings APIs",
        "openai_required": False,
    },
    {
        "id": "3_open_weight_interface",
        "complete_when": "vLLM adapter exists and is disconnected by default",
        "openai_required": False,
        "runtime": "not_connected_until_VLLM_BASE_URL",
    },
    {
        "id": "4_authorized_local_generation",
        "complete_when": "An authorized Railway GPU or external vLLM serves Qwen-class weights",
        "openai_required": False,
        "blocked_on": "gpu_or_vllm_authorization",
    },
    {
        "id": "5_supervised_finetune",
        "complete_when": "Owner-authorized SFT on synthetic-or-consented traces",
        "openai_required": False,
        "blocked_on": "training_authorization",
    },
)

SFT_SCHEMA = {
    "schema": "tlantepahtic-sft-v1",
    "fields": ("system", "user", "assistant", "split", "synthetic", "private"),
    "private_rows_to_openai": "forbidden",
}


def independence_status() -> dict:
    vllm = bool((os.getenv("VLLM_BASE_URL") or "").strip())
    train = os.getenv("TLANTEPAHTIC_TRAINING_AUTHORIZED") == "1"
    gpu = os.getenv("TLANTEPAHTIC_GPU_AUTHORIZED") == "1"
    return {
        "openai_chat_may_remain_tertiary_failover": True,
        "openai_embeddings_for_private_memory": "forbidden",
        "openai_finetune_for_private_memory": "forbidden",
        "vllm_connected": vllm,
        "training_authorized": train,
        "gpu_authorized": gpu,
        "stages": list(STAGES),
        "current_unblocked_stage": "3_open_weight_interface" if not vllm else "4_authorized_local_generation",
        "research": {
            "offline_synthetic_eval": True,
            "live_web_research_with_private_packets": False,
            "extra_openai_research_endpoint": "forbidden",
        },
    }


def refuse_training() -> None:
    if os.getenv("TLANTEPAHTIC_TRAINING_AUTHORIZED") != "1":
        raise PermissionError("supervised_training_not_authorized")
    if os.getenv("TLANTEPAHTIC_GPU_AUTHORIZED") != "1":
        raise PermissionError("gpu_not_authorized")


def validate_sft_row(row: dict) -> dict:
    if set(row) != set(SFT_SCHEMA["fields"]):
        raise ValueError("sft_row_invalid")
    if row.get("private") is True:
        raise ValueError("private_sft_row_forbidden_in_shared_export")
    if not all(isinstance(row[k], str) and row[k] for k in ("system", "user", "assistant", "split")):
        raise ValueError("sft_row_invalid")
    if row["split"] not in {"train", "eval"}:
        raise ValueError("sft_row_invalid")
    if row.get("synthetic") is not True:
        raise ValueError("only_synthetic_sft_rows_accepted_without_owner_corpus_gate")
    return row


def research_plan(questions: Iterable[str]) -> dict:
    items = [q for q in questions if isinstance(q, str) and q.strip()]
    return {
        "mode": "offline_synthetic_eval_only",
        "questions": items,
        "external_providers": [],
        "gpu": False,
        "private_packets_leave_process": False,
    }
