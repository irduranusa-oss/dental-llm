"""Map NACHGPT tlantepahtic_tool_registry names to Luna native tool specs."""
from __future__ import annotations

from server.luna_native_tools import (
    OPERATIONAL_NATIVE_TOOL_NAMES,
    openai_tools_by_names,
    openai_tools_for_role,
)

_REGISTRY_TO_LUNA: dict[str, str] = {
    "read_milling_machines": "read_lab_machines",
    "read_milling_queue": "read_lab_machines",
    "read_inventory": "read_lab_inventory",
    "read_case": "read_own_case",
    "read_case_files": "read_own_case",
    "read_backup_health": "read_processor_health",
    "read_shipping": "read_own_case_tracking",
    "read_training": "read_platform_health",
    "read_platform_health": "read_platform_health",
    "read_processor_health": "read_processor_health",
    "read_lab_review": "read_platform_health",
    "read_orchestrator_order": "read_sent_cases_overview",
}

MAX_TOOL_ITERATIONS = 3


def luna_names_from_registry_catalog(catalog: list[dict]) -> frozenset[str]:
    names: set[str] = set()
    for row in catalog or []:
        if not isinstance(row, dict):
            continue
        reg_name = str(row.get("name") or "").strip()
        luna = _REGISTRY_TO_LUNA.get(reg_name)
        if luna:
            names.add(luna)
    return frozenset(names)


def openai_tools_for_registry_catalog(*, role: str, catalog: list[dict]) -> list[dict]:
    """Intersect Luna OpenAI tool specs with the server-supplied registry catalog."""
    operational = {
        str(row.get("name") or "").strip()
        for row in catalog or []
        if isinstance(row, dict) and str(row.get("name") or "").strip() in OPERATIONAL_NATIVE_TOOL_NAMES
    }
    allowed = luna_names_from_registry_catalog(catalog)
    if operational and not allowed:
        return openai_tools_by_names(role, operational | {"decline_unauthorized_request"})
    if not allowed and not operational:
        return openai_tools_for_role(role)
    out = []
    for spec in openai_tools_for_role(role):
        fn = spec.get("function") if isinstance(spec.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        if name in allowed or name in operational or name == "decline_unauthorized_request":
            out.append(spec)
    return out


def registry_catalog_valid(catalog: list[dict]) -> bool:
    return isinstance(catalog, list) and all(
        isinstance(row, dict) and str(row.get("name") or "").strip() for row in catalog
    )