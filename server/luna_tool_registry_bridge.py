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


def _existing_openai_tools_for_registry_catalog(*, role: str, catalog: list[dict]) -> list[dict]:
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
# This tool is intentionally absent from the global role catalog and fallback
# paths. NACHGPT must explicitly offer it after checking its authenticated
# owner session/training scope and default-off feature flag. This gateway
# advertises only; NACHGPT rechecks authorization before computation.
_COGNITIVE_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_cognitive_skill",
        "description": (
            "Use a bounded read-only calculator, geometry, simulated palette vision, task planner, "
            "signal analysis, scientific concept recognition, CNN geometry, quantum uncertainty, Markov planning, nonlinear SVM scoring, local surface maps, ideal rigid-body dynamics, prime spirals, vacuum electrostatics, TLS evidence interpretation or ML method selection when useful. Supply explicit non-clinical data; never fabricate "
            "missing inputs. No case reads, files, machine control, clinical diagnosis, or model training. "
            "Results are idealized calculations or experimental capabilities, not real-world verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill": {"type": "string", "enum": [
                    "projectile", "path_clearance", "triangle_mesh", "shapes",
                    "detect", "track", "task_plan", "ml_selection", "workflow",
                    "trigonometry", "fourier", "convolution2d", "tls_security",
                    "science_concept", "quantum_uncertainty", "cnn_feature_maps",
                    "cnn_receptive_field", "markov_decision", "kernel_svm",
                    "surface_map", "rigid_body", "prime_spiral", "electrostatics",
                    "cluster_analysis", "cluster_quality", "statistical_plan", "statistical_test",
                    "tensor_operations", "llm_lifecycle", "riemann_zeta", "agent_architecture",
                    "knowledge_strategy", "evidence_fusion", "knowledge_graph", "engineering_reference", "risk_math",
                ]},
                "arguments_json": {"type": "string", "description": (
                    "JSON object; projectile: speed_m_s,angle_deg,height_m,gravity_m_s2; "
                    "path_clearance: points,obstacles,tool_radius; triangle_mesh: vertices,faces; "
                    "shapes: shape,size; detect: palette frame,min_pixels; "
                    "track: palette frames,min_pixels,max_distance; task_plan: tasks with id,depends_on; "
                    "ml_selection: objective (vision_detection selects CNN candidate); workflow: tasks with id,depends_on,skill,arguments. "
                    "trigonometry: angle_deg,axis,vector; fourier: samples,sample_rate_hz; "
                    "convolution2d: image,kernel,padding; tls_security: tls_version,key_exchange,scope,evidence_kind. "
                    "TLS interprets declared evidence only; no network/configuration change. "
                    "science_concept: label (caption/name, not image pixels), optional numeric_arguments (object with all explicit fields for the uniquely recognized scientific skill); ask for clarification if unknown or missing inputs; quantum_uncertainty: delta_x_nm,delta_p_hbar_per_nm; "
                    "cnn_feature_maps: image,filters (array of kernel,bias),padding,stride,dilation; "
                    "cnn_receptive_field: input_size,layers (array of kernel,stride,dilation,padding); "
                    "markov_decision: states (array of actions per state; each action array of [next_state,probability,reward], empty state terminal),gamma,horizon; "
                    "kernel_svm: support_vectors,dual_coefficients,bias,gamma,points; "
                    "surface_map: major_radius,minor_radius,sphere_radius,u_rad,v_rad,tangent_uv; "
                    "rigid_body: moments,omega_rad_s,duration_s; prime_spiral: max_integer. "
                    "electrostatics: operation coulomb_force with q1_uC,q2_uC,distance_m; point_field,spherical_flux,point_potential with q_uC,radius_m; cylindrical_flux with lambda_uC_per_m,radius_m,length_m (ideal infinite line). No electrical equipment diagnosis. "
                    "cluster_analysis: method (kmeans,ward,gmm),points,k; dbscan: method,points,eps,min_samples (GMM diagonal only). "
                    "cluster_quality: metric silhouette,points,labels,noise (exclude/reject); or metric elbow,k_values,inertias. "
                    "statistical_plan: goal compare_continuous,groups,design,normality,variance; or compare_categorical,table,design; association,types,relationship,design; predict,outcome,design,predictors. "
                    "statistical_test: method fisher_exact,table; or pearson,spearman,kendall_tau_b with x,y. Other tests offline; ask for assumptions. "
                    "tensor_operations: shape,data,operation,parameter (describe,index,reshape,transpose,sum_axis,contract with other shape,data,axes). "
                    "llm_lifecycle: goal (learn_general_patterns,adapt_pretrained_model,answer_with_fixed_weights,retrieve_approved_documents,unknown). "
                    "riemann_zeta: real,imag,terms; not proof or live proof-status verification. agent_architecture: goal (answer,investigate,plan,monitor,unknown); no actual health evidence. "
                    "knowledge_strategy: freshness (changing,stable,unknown),corpus_tokens,context_budget,relationships,approved_snapshot,same_scope,same_revision (last four yes/no strings). evidence_fusion: rankings,allowed_ids,limit. "
                    "knowledge_graph: edges (source,target,relation,evidence_id),allowed_ids,start,goal,relations. engineering_reference: category. risk_math: abstract formulas only, explicit inputs. "
                    "No actual machine motion, simulated action execution or fabricated model coefficients. "
                    "No patient identifiers, credentials, URLs, data sources or files."
                )},
            },
            "required": ["skill", "arguments_json"],
            "additionalProperties": False,
        },
    },
}


def openai_tools_for_registry_catalog(*, role: str, catalog: list[dict]) -> list[dict]:
    """Existing role/catalog behavior plus a single explicitly gated pure tool."""
    from copy import deepcopy
    has_skill_row = any(
        isinstance(row, dict) and row.get("name") == "run_cognitive_skill"
        and row.get("contract") == "bounded_cognitive_skill_v1"
        and row.get("read_only") is True and row.get("capability") == "training"
        for row in catalog or []
    )
    # If the new tool is the only catalog entry, do not trigger the legacy
    # empty/unrecognized-catalog fallback to unrelated operational tools.
    remaining = [row for row in catalog or [] if not (isinstance(row, dict) and row.get("name") == "run_cognitive_skill")]
    if has_skill_row and not remaining:
        tools = openai_tools_by_names(role, {"decline_unauthorized_request"})
    else:
        tools = _existing_openai_tools_for_registry_catalog(role=role, catalog=remaining)
    if has_skill_row and str(role or "").strip().upper() == "SUPER_ADMIN":
        tools.append(deepcopy(_COGNITIVE_SKILL_TOOL))
    return tools
