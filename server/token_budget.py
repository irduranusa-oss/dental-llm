"""Verified context budgeting. No provider, data store or model is assumed here.

Counters must measure the actual message template for the selected model.
A provider adapter owns the counter and the generation request.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Callable

from server.nachgpt_contract import validate_fact_packet

MARKER = "VERIFIED_NACHGPT_FACT_PACKET:\n"
SELECTION_RULE = (
    "\nThe optional context_selection object reports context reduction. "
    "Selected lists are incomplete samples, not exhaustive evidence. "
    "Never infer absent items, overall counts, or negative findings from omitted entries."
)


class ContextBudgetError(ValueError):
    """No complete and authorized evidence packet fits the requested token budget."""


@dataclass(frozen=True)
class VerifiedContextRequest:
    prefix: str
    suffix: str
    payload: dict
    question: str

    @classmethod
    def from_prompt(cls, system_prompt: str, question: str):
        before, marker, tail = system_prompt.partition(MARKER)
        if not marker or not before.startswith("NACHGPT_OPERATIONAL_MODE."):
            raise ContextBudgetError("invalid_verified_context")
        try:
            payload, end = json.JSONDecoder().raw_decode(tail)
            if not isinstance(payload, dict) or set(payload) != {"principal", "fact_packet"}:
                raise ContextBudgetError("invalid_verified_context")
            validate_fact_packet(payload["principal"], payload["fact_packet"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ContextBudgetError("invalid_verified_context") from exc
        return cls(before + marker, tail[end:], payload, question)


@dataclass(frozen=True)
class BudgetedContext:
    system_prompt: str
    user_prompt: str
    input_tokens: int
    output_tokens_reserved: int
    context_limit: int
    omitted_entries: int


def _render(request: VerifiedContextRequest, payload: dict) -> str:
    return (
        request.prefix
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + (request.suffix.split("\\nNeural relevance order (advisory;", 1)[0] + "\\nEvidence is read-only." if "context_selection" in payload and "\\nNeural relevance order (advisory;" in request.suffix else request.suffix)
        + (SELECTION_RULE if "context_selection" in payload else "")
    )


def _trim_candidate(payload: dict, original_counts: dict[str, int]) -> bool:
    """Trim only known ranked retrieval lists emitted by NACHGPT.
    
    Preserve the operational packet, observed incident/health facts, author
    workflow, principal, all memory identifiers and all non-list fields.
    Keep at least one item per list. Never guess the structure of opaque facts.
    """
    training = payload["fact_packet"]["categories"].get("training")
    if not isinstance(training, dict):
        return False
    historic = training.get("historical_incidents")
    choices = (
        ("training.historical_incidents.matches", historic, "matches"),
        ("training.results", training, "results"),
    )
    for path, owner, field in choices:
        if not isinstance(owner, dict) or owner.get("ok") is not True or owner.get("read_only") is not True:
            continue
        rows = owner.get(field)
        # These producer schemas declare count as the number of returned rows.
        if not isinstance(rows, list) or len(rows) <= 1 or type(owner.get("count")) is not int or owner["count"] != len(rows):
            continue
        if not all(isinstance(row, dict) for row in rows):
            continue
        if field == "results":
            # The semantic producer supplies a numeric relevance score.
            if not all(type(row.get("score")) in (int, float) and math.isfinite(row["score"]) for row in rows):
                continue
            idx = min(range(len(rows)), key=lambda i: (rows[i]["score"], -i))
        else:
            # Historical matches are already ordered by relevance by the sender.
            idx = len(rows) - 1
        original_counts.setdefault(path, len(rows))
        rows.pop(idx)
        owner["count"] = len(rows)
        selected = payload.setdefault("context_selection", {"complete": False, "lists": {}})
        selected["lists"][path] = {
            "original_returned_count": original_counts[path],
            "included_count": len(rows),
            "omitted_count": original_counts[path] - len(rows),
        }
        return True
    return False


class TokenBudgetManager:
    """One exact model-native counter per request; output space is reserved first."""

    def __init__(self, count_messages: Callable[[str, str], int], *, context_limit: int, output_reserve: int):
        if type(context_limit) is not int or type(output_reserve) is not int or not 0 < output_reserve < context_limit:
            raise ContextBudgetError("invalid_context_budget")
        self.count_messages = count_messages
        self.context_limit = context_limit
        self.output_reserve = output_reserve

    def assemble(self, request: VerifiedContextRequest) -> BudgetedContext:
        payload = copy.deepcopy(request.payload)
        original_counts: dict[str, int] = {}
        # Real producer lists currently contain at most 6+4 rows. Bound calls
        # even when an unexpectedly large authenticated packet is presented.
        for _ in range(12):
            try:
                validate_fact_packet(payload["principal"], payload["fact_packet"])
                system = _render(request, payload)
            except (ValueError, TypeError, KeyError) as exc:
                raise ContextBudgetError("invalid_selected_context") from exc
            tokens = self.count_messages(system, request.question)
            if type(tokens) is not int or tokens <= 0:
                raise ContextBudgetError("invalid_token_count")
            if tokens + self.output_reserve <= self.context_limit:
                selected_lists = payload.get("context_selection", {}).get("lists", {})
                omitted = sum(v["omitted_count"] for v in selected_lists.values())
                return BudgetedContext(system, request.question, tokens, self.output_reserve, self.context_limit, omitted)
            if not _trim_candidate(payload, original_counts):
                break
        raise ContextBudgetError("required_evidence_exceeds_token_budget")


def native_chat_template_counter(tokenizer):
    """Adapter for an already loaded, revision-pinned HF model tokenizer.

    Use only for text messages and with the same chat-template options as
    generation. Multimodal inputs need the model's processor/counter instead.
    No downloads, provider requests or model weights in this function.
    """
    def count(system: str, user: str) -> int:
        encoded = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        if not isinstance(encoded, (list, tuple)) or not all(type(x) is int for x in encoded):
            raise ContextBudgetError("invalid_native_tokenizer_output")
        return len(encoded)
    return count
