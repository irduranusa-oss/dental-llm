from server.luna_tool_registry_bridge import (
    MAX_TOOL_ITERATIONS,
    luna_names_from_registry_catalog,
    openai_tools_for_registry_catalog,
)


def test_registry_to_luna_intersection():
    catalog = [{"name": "read_inventory", "risk": "R0"}, {"name": "read_orchestrator_order", "risk": "R0"}]
    names = luna_names_from_registry_catalog(catalog)
    assert "read_lab_inventory" in names
    assert "read_sent_cases_overview" in names
    tools = openai_tools_for_registry_catalog(role="CEO", catalog=catalog)
    fn_names = {t["function"]["name"] for t in tools}
    assert "read_lab_inventory" in fn_names
    assert "decline_unauthorized_request" in fn_names


def test_max_iterations_cap():
    assert MAX_TOOL_ITERATIONS == 3