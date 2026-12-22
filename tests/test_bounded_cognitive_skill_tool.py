import unittest

from server.luna_tool_registry_bridge import openai_tools_for_registry_catalog
from server.luna_native_tools import openai_tools_for_role

ROW={"name":"run_cognitive_skill","read_only":True,"capability":"training","contract":"bounded_cognitive_skill_v1"}

def names(specs):
    return {s["function"]["name"] for s in specs}

class CognitiveBridgeTest(unittest.TestCase):
    def test_catalog_scoped(self):
        for role in ("CLIENT","EMPLOYEE","SUPERVISOR","LAB_ADMIN","CEO","SUPER_ADMIN"):
            baseline=openai_tools_for_registry_catalog(role=role,catalog=[{"name":"query_metric"}])
            result=openai_tools_for_registry_catalog(role=role,catalog=[{"name":"query_metric"},ROW])
            self.assertEqual(names(result)-names(baseline),{"run_cognitive_skill"} if role=="SUPER_ADMIN" else set())
            self.assertEqual(names(baseline)-names(result),set())
            self.assertNotIn("run_cognitive_skill",names(openai_tools_for_role(role)))
        self.assertEqual(names(openai_tools_for_registry_catalog(role="SUPER_ADMIN",catalog=[ROW])),
                         {"run_cognitive_skill","decline_unauthorized_request"})

    def test_no_implicit_offer(self):
        for rows in ([],[{"name":"run_cognitive_skill"}],[{**ROW,"read_only":False}],
                     [{**ROW,"contract":"wrong"}],[{**ROW,"capability":"cases"}]):
            self.assertNotIn("run_cognitive_skill",names(openai_tools_for_registry_catalog(role="SUPER_ADMIN",catalog=rows)))

    def test_schema(self):
        spec=next(s["function"] for s in openai_tools_for_registry_catalog(role="SUPER_ADMIN",catalog=[ROW])
                  if s["function"]["name"]=="run_cognitive_skill")
        self.assertEqual(set(spec["parameters"]["properties"]),{"skill","arguments_json"})
        self.assertFalse(spec["parameters"]["additionalProperties"])
        self.assertEqual(len(spec["parameters"]["properties"]["skill"]["enum"]),13)
        spec["parameters"]["properties"]["skill"]["enum"].clear()
        another=next(s["function"] for s in openai_tools_for_registry_catalog(role="SUPER_ADMIN",catalog=[ROW])
                  if s["function"]["name"]=="run_cognitive_skill")
        self.assertEqual(len(another["parameters"]["properties"]["skill"]["enum"]),13)

if __name__=="__main__":
    unittest.main()
