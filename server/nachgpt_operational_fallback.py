from __future__ import annotations

import json


def _clean(value, limit=500):
    if value is None:
        return ""
    return str(value).strip()[:limit]


def _yes_no(value, lang="es"):
    if lang == "en":
        return "Yes" if bool(value) else "No"
    return "Sí" if bool(value) else "No"


def _none_label(lang="es"):
    return "none" if lang == "en" else "ninguno"


def _lines_for_mapping(name: str, payload: dict) -> list[str]:
    out = [f"{name}:"]
    for key, value in payload.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out.append(f"- {key}: {_clean(value)}")
        elif isinstance(value, list):
            out.append(f"- {key}: {len(value)} item(s)")
    return out


def _processor_run_summary(categories: dict, lang: str = "es") -> list[str]:
    run = categories.get("processor_run") if isinstance(categories.get("processor_run"), dict) else {}
    processor = categories.get("processor") if isinstance(categories.get("processor"), dict) else {}
    intake = categories.get("intake") if isinstance(categories.get("intake"), dict) else {}
    if not run:
        return []

    case_names = [str(x).strip() for x in (run.get("case_names") or []) if str(x).strip()]
    file_rows = run.get("technical_sheet_files") if isinstance(run.get("technical_sheet_files"), list) else []
    created_rows = run.get("created_cases_during_run") if isinstance(run.get("created_cases_during_run"), list) else []
    updated_rows = run.get("updated_cases_during_run") if isinstance(run.get("updated_cases_during_run"), list) else []
    files_added_rows = run.get("files_added_during_run") if isinstance(run.get("files_added_during_run"), list) else []
    error = _clean(run.get("error")) or _none_label(lang)
    message = _clean(run.get("message")) or _none_label(lang)
    overall = _clean(intake.get("overall") or processor.get("overall")) or ("UNKNOWN" if lang == "en" else "DESCONOCIDO")

    if lang == "en":
        lines = [
            "Verified processor audit:",
            f"- Processor / intake health: {overall}",
            f"- Run ID: {_clean(run.get('run_id'))}",
            f"- Run status: {_clean(run.get('status'))}",
            f"- Started: {_clean(run.get('started_at'))}",
            f"- Finished: {_clean(run.get('finished_at'))}",
            f"- Emails processed: {_clean(run.get('processed'))}",
            f"- Processor-reported new cases: {_clean(run.get('new_cases'))}",
            "- Processor-reported created cases: " + (", ".join(case_names) if case_names else "none"),
            f"- Database-mapped cases created during run: {len(created_rows)}",
            f"- Database-mapped cases updated during run: {len(updated_rows)}",
            f"- Files added during run: {_clean(run.get('files_added_during_run_count'))}",
            f"- Files attached to processor-reported new cases: {_clean(run.get('technical_sheet_file_count'))}",
            f"- Already-processed emails skipped: {_clean(run.get('skipped_already_processed'))}",
            f"- Existing-case skips: {_clean(run.get('skipped_existing_case'))}",
            f"- Repaired cases: {len(run.get('repaired_cases') or [])}",
            f"- Partial run: {_yes_no(run.get('partial'), lang)}",
            f"- Time budget hit: {_yes_no(run.get('time_budget_hit'), lang)}",
            f"- Registered error: {error}",
            f"- Processor message: {message}",
        ]
    else:
        lines = [
            "Auditoría verificada del procesador:",
            f"- Salud procesador / intake: {overall}",
            f"- Corrida ID: {_clean(run.get('run_id'))}",
            f"- Estado de la corrida: {_clean(run.get('status'))}",
            f"- Inicio: {_clean(run.get('started_at'))}",
            f"- Fin: {_clean(run.get('finished_at'))}",
            f"- Correos procesados: {_clean(run.get('processed'))}",
            f"- Casos nuevos reportados por el procesador: {_clean(run.get('new_cases'))}",
            "- Casos creados reportados por el procesador: " + (", ".join(case_names) if case_names else "ninguno"),
            f"- Casos creados mapeados en Postgres durante la corrida: {len(created_rows)}",
            f"- Casos actualizados/tocados mapeados durante la corrida: {len(updated_rows)}",
            f"- Archivos añadidos durante la corrida: {_clean(run.get('files_added_during_run_count'))}",
            f"- Archivos asociados a casos nuevos reportados por la corrida: {_clean(run.get('technical_sheet_file_count'))}",
            f"- Correos omitidos por ya procesados: {_clean(run.get('skipped_already_processed'))}",
            f"- Casos omitidos por existir previamente: {_clean(run.get('skipped_existing_case'))}",
            f"- Casos reparados: {len(run.get('repaired_cases') or [])}",
            f"- Corrida parcial: {_yes_no(run.get('partial'), lang)}",
            f"- Límite de tiempo alcanzado: {_yes_no(run.get('time_budget_hit'), lang)}",
            f"- Error registrado: {error}",
            f"- Mensaje del procesador: {message}",
        ]

    if created_rows:
        lines.append("Cases created during run:" if lang == "en" else "Casos creados durante la corrida:")
        for row in created_rows[:20]:
            if not isinstance(row, dict):
                continue
            name = _clean(row.get("patient_name") or row.get("case_name")) or "?"
            status = _clean(row.get("status")) or "?"
            count = _clean(row.get("current_file_count"))
            lines.append(
                f"- {name} | status: {status} | current files: {count}"
                if lang == "en"
                else f"- {name} | estado: {status} | archivos actuales: {count}"
            )

    if updated_rows:
        lines.append("Cases updated during run:" if lang == "en" else "Casos actualizados/tocados durante la corrida:")
        for row in updated_rows[:20]:
            if not isinstance(row, dict):
                continue
            name = _clean(row.get("patient_name") or row.get("case_name")) or "?"
            status = _clean(row.get("status")) or "?"
            count = _clean(row.get("current_file_count"))
            lines.append(
                f"- {name} | status: {status} | current files: {count} | updated: {_clean(row.get('updated_at'))}"
                if lang == "en"
                else f"- {name} | estado: {status} | archivos actuales: {count} | actualizado: {_clean(row.get('updated_at'))}"
            )

    if files_added_rows:
        lines.append("Files added during run:" if lang == "en" else "Archivos añadidos durante la corrida:")
        for row in files_added_rows[:20]:
            if not isinstance(row, dict):
                continue
            lines.append(
                f"- {_clean(row.get('case_name'))}: {_clean(row.get('file_name'))}"
            )

    if file_rows:
        names = []
        for row in file_rows[:20]:
            if isinstance(row, dict):
                label = _clean(row.get("file_name") or row.get("name") or row.get("key"))
            else:
                label = _clean(row)
            if label:
                names.append(label)
        if names:
            lines.append(("Technical-sheet files: " if lang == "en" else "Archivos en ficha técnica: ") + ", ".join(names))
    return lines


def _employee_activity_summary(categories: dict, lang: str = "es") -> list[str]:
    activity = categories.get("employee_activity") if isinstance(categories.get("employee_activity"), dict) else {}
    if not activity:
        return []

    actions = activity.get("actions") if isinstance(activity.get("actions"), list) else []
    counts = activity.get("employee_action_counts") if isinstance(activity.get("employee_action_counts"), dict) else {}
    day = _clean(activity.get("day"))

    if lang == "en":
        lines = [
            f"Verified employee activity audit for {day}:",
            f"- Verified actions: {len(actions)}",
        ]
        if counts:
            lines.append("- Actions by employee: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
        for row in actions[:100]:
            if not isinstance(row, dict):
                continue
            employee = _clean(row.get("employee_name") or row.get("employee_id")) or "UNKNOWN"
            ts = _clean(row.get("timestamp")) or "NOT VERIFIED"
            patient = _clean(row.get("patient_name") or row.get("case_name")) or "NOT VERIFIED"
            action = _clean(row.get("action")) or "NOT VERIFIED"
            before = _clean(row.get("state_before")) or "NOT VERIFIED"
            after = _clean(row.get("state_after")) or "NOT VERIFIED"
            source = _clean(row.get("evidence_source")) or "NOT VERIFIED"
            lines.append(
                f"- {employee} | {ts} | case: {patient} | action: {action} | before: {before} | after: {after} | source: {source}"
            )
        return lines

    lines = [
        f"Auditoría verificada de actividad de trabajadores del {day}:",
        f"- Acciones verificadas: {len(actions)}",
    ]
    if counts:
        lines.append("- Acciones por empleado: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    for row in actions[:100]:
        if not isinstance(row, dict):
            continue
        employee = _clean(row.get("employee_name") or row.get("employee_id")) or "NO VERIFICADO"
        ts = _clean(row.get("timestamp")) or "NO VERIFICADO"
        patient = _clean(row.get("patient_name") or row.get("case_name")) or "NO VERIFICADO"
        action = _clean(row.get("action")) or "NO VERIFICADO"
        before = _clean(row.get("state_before")) or "NO VERIFICADO"
        after = _clean(row.get("state_after")) or "NO VERIFICADO"
        source = _clean(row.get("evidence_source")) or "NO VERIFICADO"
        lines.append(
            f"- {employee} | {ts} | caso: {patient} | acción: {action} | estado anterior: {before} | estado posterior: {after} | fuente: {source}"
        )
    return lines


def build_operational_fallback(question: str, fact_packet: dict, lang: str = "es") -> str:
    categories = fact_packet.get("categories") if isinstance(fact_packet, dict) else {}
    categories = categories if isinstance(categories, dict) else {}
    if not categories:
        return (
            "NO VERIFICADO: no hay categorias de evidencia disponibles."
            if lang == "es"
            else "NOT VERIFIED: no evidence categories are available."
        )

    processor_summary = _processor_run_summary(categories, lang)
    employee_summary = _employee_activity_summary(categories, lang)
    if processor_summary:
        lines = processor_summary
    elif employee_summary:
        lines = employee_summary
    elif lang == "en":
        lines = ["Verified NACHGPT evidence:"]
    else:
        lines = ["Evidencia verificada de NACHGPT:"]

    if not processor_summary and not employee_summary:
        for category, payload in categories.items():
            if isinstance(payload, dict):
                lines.extend(_lines_for_mapping(str(category), payload))
            else:
                lines.append(f"{category}: {_clean(payload)}")

    # The authenticated endpoint has validated each reference before fallback.
    # Describe evidence available in this packet, never claim live memory health.
    training = categories.get("training")
    memory = training.get("memory_context") if isinstance(training, dict) else None
    if isinstance(memory, dict) and isinstance(memory.get("layers"), dict):
        lines.append("Memory evidence in this packet:" if lang == "en" else "Evidencia de memorias en este paquete:")
        for role, label in (("episodic", "Episodica"), ("semantic", "Semantica"),
                            ("procedural", "Procedimental"), ("operational", "Operativa")):
            layer = memory["layers"].get(role, {})
            refs = layer.get("references", []) if isinstance(layer, dict) else []
            established = isinstance(refs, list) and bool(refs) and layer.get("status") == "packet_evidence_present"
            status = ", ".join(str(ref) for ref in refs) if established else (
                "not established" if lang == "en" else "no establecida")
            lines.append(f"- {role if lang == 'en' else label}: {status}")
        lines.append("Model generation unavailable; references do not certify live memory health."
                     if lang == "en" else "Generacion neuronal no disponible; las referencias no certifican la salud de las memorias.")
    sources = fact_packet.get("sources") if isinstance(fact_packet.get("sources"), list) else []
    if sources:
        if lang == "en":
            lines.append("Sources: " + ", ".join(_clean(x, 120) for x in sources))
        else:
            lines.append("Fuentes: " + ", ".join(_clean(x, 120) for x in sources))

    if lang == "en":
        lines.append("No unsupported causes or conclusions were inferred.")
    else:
        lines.append("No se infirieron causas ni conclusiones no respaldadas.")

    return "\n".join(lines)
