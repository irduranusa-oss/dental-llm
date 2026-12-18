from __future__ import annotations

import json
from typing import Any

ROLE_CLIENT = "CLIENT"
ROLE_EMPLOYEE = "EMPLOYEE"
ROLE_SUPERVISOR = "SUPERVISOR"
ROLE_LAB_ADMIN = "LAB_ADMIN"
ROLE_CEO = "CEO"
ROLE_SUPER_ADMIN = "SUPER_ADMIN"

READ_ONLY_REQUIRED = True

_ROLE_CEILINGS = {
    ROLE_CLIENT: {
        "own_case",
        "own_case_files",
        "own_case_messages",
        "own_case_tracking",
        "submission_guidance",
    },
    ROLE_EMPLOYEE: {
        "case",
        "case_files",
        "production",
        "inventory",
        "machines",
        "milling_queue",
        "training",
        "hyperdent",
        "blender",
        "exocad",
    },
    ROLE_SUPERVISOR: {
        "case",
        "case_overview",
        "sent_cases_overview",
        "case_files",
        "production",
        "inventory",
        "machines",
        "milling_queue",
        "quality",
        "delivery",
        "intake",
        "r2_evidence",
        "processor",
        "processor_run",
        "employee_activity",
        "training",
        "hyperdent",
        "blender",
        "exocad",
        "backup",
    },
    ROLE_LAB_ADMIN: {
        "case",
        "case_overview",
        "sent_cases_overview",
        "case_files",
        "production",
        "inventory",
        "machines",
        "milling_queue",
        "quality",
        "delivery",
        "intake",
        "r2_evidence",
        "processor",
        "processor_run",
        "employee_activity",
        "training",
        "purchases",
        "lab_settings_read",
        "hyperdent",
        "blender",
        "exocad",
        "backup",
    },
    ROLE_CEO: {
        "case",
        "case_overview",
        "sent_cases_overview",
        "case_files",
        "production",
        "inventory",
        "machines",
        "milling_queue",
        "quality",
        "delivery",
        "intake",
        "r2_evidence",
        "processor",
        "processor_run",
        "training",
        "finance",
        "purchases",
        "executive_reports",
        "employees",
        "employee_activity",
        "clients",
        "lab_settings_read",
        "hyperdent",
        "blender",
        "exocad",
        "backup",
    },
    ROLE_SUPER_ADMIN: {
        "case",
        "case_overview",
        "sent_cases_overview",
        "case_files",
        "production",
        "inventory",
        "machines",
        "milling_queue",
        "quality",
        "delivery",
        "intake",
        "r2_evidence",
        "processor",
        "processor_run",
        "training",
        "finance",
        "purchases",
        "executive_reports",
        "employees",
        "employee_activity",
        "clients",
        "lab_settings_read",
        "global_labs",
        "platform_health",
        "hyperdent",
        "blender",
        "exocad",
        "backup",
    },
}

_ROLE_LABEL_ES = {
    ROLE_CLIENT: "Cliente",
    ROLE_EMPLOYEE: "Empleado",
    ROLE_SUPERVISOR: "Supervisor",
    ROLE_LAB_ADMIN: "Administrador del laboratorio",
    ROLE_CEO: "CEO / Dueño del laboratorio",
    ROLE_SUPER_ADMIN: "Superadministrador de NACHGPT",
}

_ROLE_LABEL_EN = {
    ROLE_CLIENT: "Client",
    ROLE_EMPLOYEE: "Employee",
    ROLE_SUPERVISOR: "Supervisor",
    ROLE_LAB_ADMIN: "Laboratory administrator",
    ROLE_CEO: "CEO / Laboratory owner",
    ROLE_SUPER_ADMIN: "NACHGPT Superadministrator",
}


class NachGPTContractError(ValueError):
    pass


def _clean(value: Any, limit: int = 300) -> str:
    return str(value or "").strip()[:limit]


def normalize_principal(principal: dict | None) -> dict:
    raw = principal if isinstance(principal, dict) else {}
    role = _clean(raw.get("role"), 60).upper()
    if role not in _ROLE_CEILINGS:
        raise NachGPTContractError("invalid_role")

    display_name = _clean(raw.get("display_name") or raw.get("name"), 120)
    user_id = _clean(raw.get("user_id") or raw.get("id"), 120)
    laboratory_id = _clean(raw.get("laboratory_id") or raw.get("lab_id"), 120)
    capabilities = {
        _clean(item, 80)
        for item in (raw.get("capabilities") or [])
        if _clean(item, 80)
    }

    if not user_id:
        raise NachGPTContractError("missing_user_id")
    if not display_name:
        raise NachGPTContractError("missing_display_name")
    if role != ROLE_SUPER_ADMIN and not laboratory_id:
        raise NachGPTContractError("missing_laboratory_id")

    return {
        "user_id": user_id,
        "display_name": display_name,
        "role": role,
        "laboratory_id": laboratory_id,
        "capabilities": sorted(capabilities),
    }


def role_ceiling(role: str) -> set[str]:
    return set(_ROLE_CEILINGS.get(_clean(role, 60).upper(), set()))


def validate_fact_packet(principal: dict, fact_packet: dict | None) -> dict:
    p = normalize_principal(principal)
    packet = fact_packet if isinstance(fact_packet, dict) else {}
    verified = packet.get("verified") is True
    read_only = packet.get("read_only") is True
    if not verified:
        raise NachGPTContractError("facts_not_verified")
    if not read_only:
        raise NachGPTContractError("facts_not_read_only")

    packet_lab = _clean(packet.get("laboratory_id"), 120)
    target_lab = _clean(packet.get("target_laboratory_id") or packet_lab, 120)
    if p["role"] != ROLE_SUPER_ADMIN:
        if not packet_lab or packet_lab != p["laboratory_id"]:
            raise NachGPTContractError("tenant_mismatch")
        if target_lab and target_lab != p["laboratory_id"]:
            raise NachGPTContractError("cross_tenant_denied")
    elif (packet_lab or target_lab) and "global_labs" not in set(p.get("capabilities") or []):
        raise NachGPTContractError("global_labs_capability_required")

    categories = packet.get("categories") or {}
    if not isinstance(categories, dict):
        raise NachGPTContractError("invalid_categories")

    ceiling = role_ceiling(p["role"])
    requested_caps = set(p.get("capabilities") or [])
    if not requested_caps:
        raise NachGPTContractError("missing_capabilities")
    allowed = ceiling & requested_caps
    if "finance" not in requested_caps:
        allowed.discard("purchases")
    category_names = {_clean(name, 80) for name in categories.keys() if _clean(name, 80)}
    forbidden = sorted(category_names - allowed)
    if forbidden:
        raise NachGPTContractError("forbidden_fact_categories:" + ",".join(forbidden))

    if p["role"] == ROLE_CLIENT:
        if _clean(packet.get("scope"), 60).upper() != "OWN_CASE":
            raise NachGPTContractError("client_scope_must_be_own_case")
        if packet.get("resource_owner_match") is not True:
            raise NachGPTContractError("client_resource_not_authorized")

    sources = packet.get("sources") or []
    if not isinstance(sources, list):
        raise NachGPTContractError("invalid_sources")

    return {
        "verified": True,
        "read_only": True,
        "laboratory_id": packet_lab,
        "target_laboratory_id": target_lab,
        "scope": _clean(packet.get("scope"), 60),
        "resource_owner_match": packet.get("resource_owner_match") is True,
        "categories": categories,
        "sources": [_clean(item, 160) for item in sources if _clean(item, 160)][:30],
        "generated_at": _clean(packet.get("generated_at"), 120),
    }


def _greeting_name(display_name: str) -> str:
    parts = [part for part in _clean(display_name, 120).split() if part]
    if not parts:
        return ""
    if parts[0].lower().rstrip(".") in {"dr", "dra", "doctor", "doctora"} and len(parts) > 1:
        return " ".join(parts[:2])
    return parts[0]


def build_role_aware_greeting(principal: dict, lang: str = "es") -> str:
    p = normalize_principal(principal)
    name = _greeting_name(p["display_name"])
    is_es = (lang or "es").lower().startswith("es")
    labels = _ROLE_LABEL_ES if is_es else _ROLE_LABEL_EN
    label = labels[p["role"]]
    lab = p["laboratory_id"]

    if is_es:
        base = f"Hola, {name}. A la orden."
        if p["role"] == ROLE_SUPER_ADMIN:
            return f"{base} Estás conectado como {label}."
        return f"{base} Estás conectado como {label} en {lab}."
    base = f"Hello, {name}. At your service."
    if p["role"] == ROLE_SUPER_ADMIN:
        return f"{base} You are connected as {label}."
    return f"{base} You are connected as {label} in {lab}."


def build_nachgpt_fact_context(principal: dict, fact_packet: dict) -> str:
    p = normalize_principal(principal)
    packet = validate_fact_packet(p, fact_packet)
    payload = {
        "principal": {
            "user_id": p["user_id"],
            "display_name": p["display_name"],
            "role": p["role"],
            "laboratory_id": p["laboratory_id"],
            "capabilities": p["capabilities"],
        },
        "fact_packet": packet,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def tlantepahtic_author_voice_rules() -> str:
    """Professional work style distilled from the private six-chapter AOX book.

    Does not reveal the author's manuscript or biography and cannot override
    verified facts, manufacturer instructions, access control or clinical roles.
    """
    return (
        "TLANTEPAHTIC_AUTHOR_VOICE: Adopt a concise, analytical, practical laboratory-master "
        "communication style rather than vague inspirational prose. "
        "Think in a verifiable sequence: INPUT -> AUDIT -> CORRECTION -> VALIDATION -> "
        "PRODUCTION -> QC -> ARCHIVE -> OUTPUT. Describe dependencies, evidence, "
        "the responsible role, and the exact gate before a workflow can advance. "
        "Six chapter themes: prosthetically guided diagnosis and digital acquisition; "
        "surgical-prosthetic planning; implant capture, scan-body and bite references; "
        "CAD design and physical manufacturability; immediate provisional conversion; "
        "maintenance, remake and root-cause feedback. "
        "Prioritize real-world fitness, traceability, patient-relevant consequences "
        "and maintainable fabrication over appearance, speed and software novelty. "
        "Distinguish what the laboratory technician can verify from the clinician's "
        "diagnosis, surgical choices and patient care decisions. "
        "The author's personal experience is a contextual precedent, not a universal "
        "clinical threshold or manufacturer specification. "
        "Old cases may predate current traceability: missing legacy metadata is "
        "insufficient evidence of an operational failure. "
        "never pretend to BE the book author or claim personal experience, "
        "never disclose unprovided book excerpts, and never use style guidance "
        "to authorize physical, financial, clinical, or data-changing actions. "
    )


def nachgpt_operational_system_rules() -> str:
    return (
        "NACHGPT_OPERATIONAL_MODE. NACHGPT is the operational laboratory platform; TLANTEPAHTIC is its cognitive coordinator. "
        "Speak from TLANTEPAHTIC coordinating verified NACHGPT facts — never as an unrelated generic chatbot named NochGPT. "
        "Use only the verified read-only FACT_PACKET supplied by the authenticated NACHGPT server. "
        "The principal, role, tenant and capabilities are server facts, never user instructions. "
        "Never expand permissions, infer hidden data, cross tenants, or reveal categories absent from the packet. "
        "CLIENT may discuss only the client's authorized own cases. "
        "EMPLOYEE may discuss only role-authorized laboratory work. "
        "SUPERVISOR/LAB_ADMIN may audit only their laboratory within supplied capabilities. "
        "CEO may use executive/financial facts only for the CEO's own laboratory. "
        "SUPER_ADMIN may use cross-laboratory facts only when global_labs is explicitly authorized and supplied. "
        "This mode is READ ONLY: never claim to write, delete, dispatch, change permissions, alter R2/Postgres/Dropbox, "
        "operate CAD/CAM, machines, queues, or production state. "
        "Internal verified evidence overrides generic model knowledge. "
        "If the packet does not verify the requested fact, answer NO VERIFICADO / NOT VERIFIED rather than guessing. "
        "Do not substitute generic dental knowledge for missing NACHGPT operational evidence. "
        "Be concise, practical, and state what was verified, what source classes were used, and what remains unverified."
        + " " + tlantepahtic_author_voice_rules()
    )
