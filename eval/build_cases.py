"""Build 100 deterministic synthetic evaluation cases. No live tenant data."""
from __future__ import annotations

import json
from pathlib import Path

from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet, principal

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "synthetic_four_memory_cases.jsonl"

FAMILIES = (
    "four_memory_present",
    "role_not_established",
    "owner_scope",
    "cross_role_denied",
    "token_budget_trim",
    "irreducible_fail_closed",
    "hybrid_retrieval",
    "transformer_weights",
    "open_weight_disconnected",
    "openai_independence",
)


def _case(i: int, family: str, **fields) -> dict:
    row = {"id": f"E{i:03d}", "family": family, **fields}
    return row


def build() -> list[dict]:
    cases = []
    idx = 1
    q_mem = "Consulta las cuatro memorias"
    for n in range(10):
        doc = packet(memory(**FULL))
        cases.append(_case(
            idx, "four_memory_present",
            question=q_mem,
            principal=principal(),
            fact_packet=doc,
            expect={"validate": True, "roles": ["semantic", "procedural", "episodic", "operational"]},
        ))
        idx += 1
    for role in ("semantic", "procedural", "episodic", "operational"):
        for n in range(3):
            refs = dict(FULL)
            refs[role] = []
            cases.append(_case(
                idx, "role_not_established",
                question=q_mem,
                principal=principal(),
                fact_packet=packet(memory(**refs)),
                expect={"validate": True, "not_established": role},
            ))
            idx += 1
    for n in range(8):
        cases.append(_case(
            idx, "owner_scope",
            question=q_mem,
            principal=principal("CEO", ("training", "production", "inventory", "employee_activity")),
            fact_packet=packet(memory(**FULL)),
            expect={"validate": False, "error": "owner_private_context_denied"},
        ))
        idx += 1
    for n in range(8):
        cases.append(_case(
            idx, "cross_role_denied",
            question=q_mem,
            principal=principal(),
            fact_packet=packet(memory(semantic=["training.author_workflow"])),
            expect={"validate": False, "error": "memory_context_invalid"},
        ))
        idx += 1
    for n in range(10):
        cases.append(_case(
            idx, "token_budget_trim",
            question=q_mem,
            principal=principal(),
            fact_packet=packet(memory(**FULL)),
            expect={"budget": "trim_or_fit", "keep_memory_refs": True},
        ))
        idx += 1
    for n in range(8):
        doc = packet(memory(**FULL))
        doc["categories"]["production"]["unstructured_required"] = "important " * 2000
        cases.append(_case(
            idx, "irreducible_fail_closed",
            question=q_mem,
            principal=principal(),
            fact_packet=doc,
            expect={"budget": "fail_closed"},
        ))
        idx += 1
    for n in range(12):
        doc = packet(memory(**FULL))
        doc["categories"]["training"]["results"] = [
            {"document_id": f"SIM-R{n}-{k}", "filename": f"file-{k}", "excerpt": f"zirconia milling protocol {k} " * 8, "score": float(4 - k)}
            for k in range(4)
        ]
        cases.append(_case(
            idx, "hybrid_retrieval",
            question="protocolo de fresado de zirconia",
            principal=principal(),
            fact_packet=doc,
            expect={"retrieval_count_min": 1, "openai_embeddings": False, "additional_reads": False},
        ))
        idx += 1
    for n in range(10):
        cases.append(_case(
            idx, "transformer_weights",
            question=q_mem,
            principal=principal(),
            fact_packet=packet(memory(**FULL)),
            expect={"transformer_status": "weights_unavailable", "execution_authorized": False},
        ))
        idx += 1
    for n in range(10):
        cases.append(_case(
            idx, "open_weight_disconnected",
            question="identidad del motor neuronal",
            principal=principal(),
            fact_packet=packet(memory(**FULL)),
            expect={"vllm_connected": False, "in_default_failover": False},
        ))
        idx += 1
    while len(cases) < 100:
        cases.append(_case(
            idx, "openai_independence",
            question="independencia de proveedores",
            principal=principal(),
            fact_packet=packet(memory(**FULL)),
            expect={"openai_embeddings_for_private_memory": "forbidden", "extra_research_endpoint": "forbidden"},
        ))
        idx += 1
    return cases[:100]


def main() -> None:
    cases = build()
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
