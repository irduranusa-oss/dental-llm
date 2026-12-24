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
        instruction=spec["parameters"]["properties"]["arguments_json"]["description"]
        self.assertIn("numeric_arguments",instruction)
        self.assertIn("ask for clarification",instruction)
        self.assertIn("not image pixels",instruction)
        expected = {"projectile","path_clearance","triangle_mesh","shapes","detect","track",
                    "task_plan","ml_selection","workflow","trigonometry","fourier","convolution2d","tls_security",
                    "science_concept","quantum_uncertainty","cnn_feature_maps","cnn_receptive_field",
                    "markov_decision","kernel_svm","surface_map","rigid_body","prime_spiral","electrostatics",
                    "cluster_analysis","cluster_quality","statistical_plan","statistical_test",
                    "tensor_operations","llm_lifecycle","riemann_zeta","agent_architecture","knowledge_strategy","evidence_fusion","knowledge_graph","engineering_reference","risk_math"}
        self.assertEqual(set(spec["parameters"]["properties"]["skill"]["enum"]),expected)
        spec["parameters"]["properties"]["skill"]["enum"].clear()
        another=next(s["function"] for s in openai_tools_for_registry_catalog(role="SUPER_ADMIN",catalog=[ROW])
                  if s["function"]["name"]=="run_cognitive_skill")
        self.assertEqual(set(another["parameters"]["properties"]["skill"]["enum"]),expected)

if __name__=="__main__":
    unittest.main()
