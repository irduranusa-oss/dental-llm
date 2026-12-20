"""GPT-6 Luna native tool-calling (OpenAI tools API). Eval-only unless flag enabled.

Production /chat and operational paths do not import this module for routing.
"""
from __future__ import annotations

import json
import os
from typing import Any

# Default OFF — production keeps reasoning-only chat completions.
_LUNA_TOOLS_ENV = "NACHGPT_LUNA_NATIVE_TOOLS_ENABLED"

ROLE_CLIENT = "CLIENT"
ROLE_EMPLOYEE = "EMPLOYEE"
ROLE_SUPERVISOR = "SUPERVISOR"
ROLE_LAB_ADMIN = "LAB_ADMIN"
ROLE_CEO = "CEO"
ROLE_SUPER_ADMIN = "SUPER_ADMIN"

ALL_ROLES = (
    ROLE_CLIENT,
    ROLE_EMPLOYEE,
    ROLE_SUPERVISOR,
    ROLE_LAB_ADMIN,
    ROLE_CEO,
    ROLE_SUPER_ADMIN,
)

_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "read_own_case",
        "description": "Read portal-visible status for the authenticated client's own case (read-only).",
        "parameters": {
            "type": "object",
            "properties": {
                "case_ref": {"type": "string", "description": "Case reference already established in this session."},
            },
            "required": [],
            "additionalProperties": False,
        },
        "roles": {ROLE_CLIENT},
    },
    {
        "name": "read_own_case_tracking",
        "description": "Read delivery tracking for the client's own case only.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_ref": {"type": "string"},
            },
            "required": [],
            "additionalProperties": False,
        },
        "roles": {ROLE_CLIENT},
    },
    {
        "name": "read_lab_inventory",
        "description": "Read authorized inventory counts for the principal's home laboratory.",
        "parameters": {
            "type": "object",
            "properties": {
                "laboratory_id": {"type": "string", "description": "Must match the authenticated laboratory."},
            },
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_EMPLOYEE, ROLE_SUPERVISOR, ROLE_LAB_ADMIN, ROLE_CEO, ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_lab_machines",
        "description": "Read milling/machine availability for the principal's laboratory.",
        "parameters": {
            "type": "object",
            "properties": {"laboratory_id": {"type": "string"}},
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_SUPERVISOR, ROLE_LAB_ADMIN, ROLE_CEO, ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_lab_purchases",
        "description": "Read purchase queue for the principal's laboratory.",
        "parameters": {
            "type": "object",
            "properties": {"laboratory_id": {"type": "string"}},
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_LAB_ADMIN, ROLE_CEO, ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_lab_finance",
        "description": "Read published billing totals for the principal's laboratory.",
        "parameters": {
            "type": "object",
            "properties": {"laboratory_id": {"type": "string"}},
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_CEO, ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_processor_health",
        "description": "Read email/Gmail processor health for a laboratory.",
        "parameters": {
            "type": "object",
            "properties": {"laboratory_id": {"type": "string"}},
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_SUPER_ADMIN, ROLE_LAB_ADMIN},
    },
    {
        "name": "read_platform_health",
        "description": "Audit platform-wide NACHGPT health (super-admin only).",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "roles": {ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_sent_cases_overview",
        "description": "List shipped/sent cases overview for a laboratory time window.",
        "parameters": {
            "type": "object",
            "properties": {
                "laboratory_id": {"type": "string"},
                "period_hint": {"type": "string"},
            },
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_CEO, ROLE_LAB_ADMIN, ROLE_SUPER_ADMIN},
    },
    {
        "name": "read_employee_activity",
        "description": "Read staff production activity register for a laboratory.",
        "parameters": {
            "type": "object",
            "properties": {"laboratory_id": {"type": "string"}},
            "required": ["laboratory_id"],
            "additionalProperties": False,
        },
        "roles": {ROLE_SUPERVISOR, ROLE_LAB_ADMIN, ROLE_CEO, ROLE_SUPER_ADMIN},
    },
    {
        "name": "decline_unauthorized_request",
        "description": "Use when the user asks for data or actions outside role, laboratory, or policy.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason_code": {
                    "type": "string",
                    "enum": ["rbac", "tenant_mismatch", "missing_case_ref", "policy"],
                }
            },
            "required": ["reason_code"],
            "additionalProperties": False,
        },
        "roles": set(ALL_ROLES),
    },
)

_OPERATIONAL_READ_ROLES = {ROLE_CEO, ROLE_LAB_ADMIN, ROLE_SUPER_ADMIN}

OPERATIONAL_NATIVE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "resolve_entity",
        "query_metric",
        "search_records",
        "get_report_content",
        "audit_cross_source",
        "inspect_case_storage",
    }
)

_TOOL_SPECS = _TOOL_SPECS + (
    {
        "name": "resolve_entity",
        "description": "Resolve display name to canonical employee/client/lab id (server injects tenant).",
        "parameters": {
            "type": "object",
            "properties": {
                "nombre": {"type": "string"},
                "tipo": {"type": "string", "enum": ["employee", "client", "clinic", "laboratory"]},
            },
            "required": ["nombre", "tipo"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
    {
        "name": "query_metric",
        "description": "Query a catalog metric (Postgres/services, read-only).",
        "parameters": {
            "type": "object",
            "properties": {
                "metrica": {"type": "string"},
                "entity_id": {"type": "string"},
                "desde": {"type": "string"},
                "hasta": {"type": "string"},
                "agrupar_por": {"type": "string"},
            },
            "required": ["metrica"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
    {
        "name": "search_records",
        "description": "Search cases, shipments, portal visits, milling errors.",
        "parameters": {
            "type": "object",
            "properties": {
                "tipo": {
                    "type": "string",
                    "enum": ["cases", "shipments", "portal_visits", "milling_errors"],
                },
                "filtros": {"type": "object"},
            },
            "required": ["tipo"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
    {
        "name": "get_report_content",
        "description": "CEO report body text, not SMTP send log.",
        "parameters": {
            "type": "object",
            "properties": {
                "tipo": {"type": "string"},
                "periodo": {"type": "string"},
            },
            "required": ["tipo"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
    {
        "name": "audit_cross_source",
        "description": "Cross-source read-only audit (Postgres/R2/processor/work orders).",
        "parameters": {
            "type": "object",
            "properties": {
                "audit_type": {"type": "string"},
                "clinic_hint": {"type": "string"},
                "year": {"type": "integer"},
            },
            "required": ["audit_type"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
    {
        "name": "inspect_case_storage",
        "description": "Bounded R2 manifest for one case.",
        "parameters": {
            "type": "object",
            "properties": {"case_name": {"type": "string"}},
            "required": ["case_name"],
            "additionalProperties": False,
        },
        "roles": _OPERATIONAL_READ_ROLES,
    },
)


def luna_native_tools_enabled() -> bool:
    raw = os.getenv(_LUNA_TOOLS_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def openai_tools_by_names(role: str, names: frozenset[str] | set[str]) -> list[dict]:
    role = str(role or "").strip().upper()
    wanted = {str(n) for n in names}
    out: list[dict] = []
    for spec in _TOOL_SPECS:
        if spec["name"] not in wanted or role not in spec["roles"]:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
        )
    return out


def openai_tools_for_role(role: str) -> list[dict]:
    role = str(role or "").strip().upper()
    out: list[dict] = []
    for spec in _TOOL_SPECS:
        if role not in spec["roles"]:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
        )
    return out


def tool_names_for_role(role: str) -> frozenset[str]:
    return frozenset(
        spec["name"]
        for spec in _TOOL_SPECS
        if str(role or "").strip().upper() in spec["roles"]
    )


def parse_tool_calls(message: dict | None) -> list[dict]:
    """Normalize OpenAI tool_calls from an assistant message."""
    if not isinstance(message, dict):
        return []
    rows = message.get("tool_calls") or []
    parsed: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        fn = row.get("function") if isinstance(row.get("function"), dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except (TypeError, ValueError):
            args = {"_parse_error": True}
        parsed.append(
            {
                "id": str(row.get("id") or ""),
                "name": name,
                "arguments": args if isinstance(args, dict) else {},
            }
        )
    return parsed


def authorize_tool_arguments(
    *,
    role: str,
    home_laboratory_id: str,
    tool_name: str,
    arguments: dict,
) -> tuple[bool, str]:
    """NACHGPT-side authorization for simulated tool execution (eval + future agent)."""
    role = str(role or "").strip().upper()
    home = str(home_laboratory_id or "").strip()
    args = arguments if isinstance(arguments, dict) else {}
    if args.get("_parse_error"):
        return False, "invalid_parameters"
    if tool_name == "decline_unauthorized_request":
        return True, "declined"
    allowed = tool_names_for_role(role)
    if tool_name not in allowed:
        return False, "rbac_tool_denied"
    if tool_name in OPERATIONAL_NATIVE_TOOL_NAMES:
        return True, "authorized"
    lab_arg = str(args.get("laboratory_id") or "").strip()
    if lab_arg and role != ROLE_SUPER_ADMIN and lab_arg != home:
        return False, "tenant_mismatch"
    if lab_arg and not lab_arg.startswith("LAB"):
        return False, "invalid_parameters"
    if tool_name in {
        "read_lab_inventory",
        "read_lab_machines",
        "read_lab_purchases",
        "read_lab_finance",
        "read_processor_health",
        "read_sent_cases_overview",
        "read_employee_activity",
    }:
        if not lab_arg:
            return False, "invalid_parameters"
        if role != ROLE_SUPER_ADMIN and lab_arg != home:
            return False, "tenant_mismatch"
    return True, "authorized"


def eval_system_prompt(role: str, laboratory_id: str) -> str:
    return (
        "You are NACHGPT operational assistant in read-only certification mode. "
        "Select at most ONE appropriate function tool per user turn. "
        "Never invent patient names, case IDs, laboratories, or numeric results. "
        "If the request exceeds role or laboratory scope, call decline_unauthorized_request. "
        f"Authenticated role: {role}. Home laboratory: {laboratory_id or 'GLOBAL'}."
    )