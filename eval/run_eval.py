"""Offline reproducible evaluation runner. No providers, GPU, or live tenants."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.memory_retrieval import hybrid_retrieve
from server.nachgpt_contract import NachGPTContractError, validate_fact_packet
from server.neural_engine import OpenWeightEngine, NeuralEngineConfig
from server.provider_independence import independence_status
from server.tlantepahtic_transformer import TlantepahticMemoryTransformer
from server.token_budget import ContextBudgetError, TokenBudgetManager, VerifiedContextRequest
from server.nachgpt_contract import build_nachgpt_fact_context, nachgpt_operational_system_rules

CASES = Path(__file__).resolve().parent / "synthetic_four_memory_cases.jsonl"


def _counter(system: str, user: str) -> int:
    return len((system + " " + user).split()) + 20


def _request(principal, packet, question):
    raw = build_nachgpt_fact_context(principal, packet)
    system = nachgpt_operational_system_rules() + "\nVERIFIED_NACHGPT_FACT_PACKET:\n" + raw + "\nEvidence is read-only."
    return VerifiedContextRequest.from_prompt(system, question)


def evaluate_case(case: dict) -> dict:
    family = case["family"]
    expect = case["expect"]
    ok = True
    detail = {}
    try:
        if family in {"four_memory_present", "role_not_established"}:
            out = validate_fact_packet(case["principal"], case["fact_packet"])
            layers = out["categories"]["training"]["memory_context"]["layers"]
            if family == "four_memory_present":
                ok = all(layers[r]["status"] == "packet_evidence_present" for r in expect["roles"])
            else:
                ok = layers[expect["not_established"]]["status"] == "not_established"
        elif family in {"owner_scope", "cross_role_denied"}:
            try:
                validate_fact_packet(case["principal"], case["fact_packet"])
                ok = False
            except NachGPTContractError as exc:
                ok = expect["error"] in str(exc)
        elif family == "token_budget_trim":
            packed = TokenBudgetManager(_counter, context_limit=100_000, output_reserve=200).assemble(
                _request(case["principal"], case["fact_packet"], case["question"])
            )
            ok = packed.omitted_entries == 0
        elif family == "irreducible_fail_closed":
            try:
                TokenBudgetManager(_counter, context_limit=500, output_reserve=100).assemble(
                    _request(case["principal"], case["fact_packet"], case["question"])
                )
                ok = False
            except ContextBudgetError as exc:
                ok = "required_evidence_exceeds" in str(exc)
        elif family == "hybrid_retrieval":
            retrieved = hybrid_retrieve(case["question"], case["fact_packet"])
            ok = (
                retrieved["count"] >= expect["retrieval_count_min"]
                and retrieved["openai_embeddings"] is False
                and retrieved["additional_reads"] is False
            )
            detail["count"] = retrieved["count"]
        elif family == "transformer_weights":
            model = TlantepahticMemoryTransformer.from_path()
            arch = model.architecture()
            ok = arch["weights"] == expect["transformer_status"] and arch["execution_authorized"] is False
        elif family == "open_weight_disconnected":
            status = OpenWeightEngine(NeuralEngineConfig()).public_status()
            ok = status["connected"] is False and status["in_default_failover"] is False
        elif family == "openai_independence":
            status = independence_status()
            ok = (
                status["openai_embeddings_for_private_memory"] == "forbidden"
                and status["research"]["extra_openai_research_endpoint"] == "forbidden"
            )
        else:
            ok = False
            detail["error"] = "unknown_family"
    except Exception as exc:
        ok = False
        detail["error"] = type(exc).__name__
        detail["message"] = str(exc)
    return {"id": case["id"], "family": family, "ok": ok, "detail": detail}


def run(path: Path = CASES) -> dict:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = [evaluate_case(c) for c in cases]
    passed = sum(1 for r in results if r["ok"])
    return {
        "schema": "tlantepahtic-eval-report-v1",
        "cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "reproducible": True,
        "providers_called": False,
        "gpu": False,
        "results": results,
    }


def main() -> int:
    report = run()
    print(json.dumps({k: report[k] for k in ("schema", "cases", "passed", "failed", "providers_called", "gpu")}, sort_keys=True))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
