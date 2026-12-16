"""Receiver-side personality and privacy regression checks."""
import json
import unittest
from server.nachgpt_contract import (
    NachGPTContractError, build_nachgpt_fact_context,
    validate_fact_packet, nachgpt_operational_system_rules,
)


def principal(role="SUPER_ADMIN", caps=None):
    return {"user_id":"SYNTH_OWNER","display_name":"Synthetic User","role":role,
            "laboratory_id":"LAB001","capabilities":caps if caps is not None else ["training","global_labs"]}


def packet(categories):
    return {"verified":True,"read_only":True,"laboratory_id":"LAB001",
            "target_laboratory_id":"LAB001","scope":"PLATFORM","categories":categories,"sources":[]}


def profile():
    trait_ids=["reference_first","anticipate_dependencies","verify_not_appearance",
               "end_to_end","continuity_over_speed","learn_from_results"]
    return {"ok":True,"read_only":True,"profile_id":"engineering-criterion-aox-v1",
            "scope":"superadmin_workflow_context_only","training_authorized":False,
            "not_runtime_evidence":True,"no_autonomous_actions":True,
            "original_manuscript_not_copied":True,
            "traits":[{"id":name,"chapter":f"{i+1:02d}","behavior":"Synthetic behavior",
                       "source_sha256":"a"*64} for i,name in enumerate(trait_ids)],
            "response_order":["result"],"self_knowledge":["limits"],"boundaries":["read only"]}


class PersonalityContractTests(unittest.TestCase):
    def test_owner_profile_and_older_sender_compatible(self):
        p=principal()
        for author in ({"ok":True},{"ok":True,"personality_context":profile()}):
            d=packet({"training":{"author_workflow":author}})
            self.assertEqual(validate_fact_packet(p,d)["categories"]["training"]["author_workflow"],author)
            self.assertTrue(json.loads(build_nachgpt_fact_context(p,d))["fact_packet"]["verified"])


    def test_other_roles_cannot_receive_owner_context(self):
        for role in ("EMPLOYEE","SUPERVISOR","LAB_ADMIN","CEO"):
            with self.subTest(role=role):
                p=principal(role,["training"])
                d=packet({"training":{"author_workflow":{"personality_context":profile()}}})
                with self.assertRaisesRegex(NachGPTContractError,"owner_private_context_denied"):
                    validate_fact_packet(p,d)
                self.assertTrue(validate_fact_packet(p,packet({"training":{"results":[]}}))["verified"])


    def test_nested_private_context_is_denied_even_with_owner_role(self):
        d=packet({"training":{"results":[{"personality_context":profile()}]}})
        with self.assertRaisesRegex(NachGPTContractError,"owner_private_context_denied"):
            validate_fact_packet(principal(),d)


    def test_invalid_or_escalating_profile_fails_closed(self):
        updates=[{"training_authorized":True},{"no_autonomous_actions":False},
            {"read_only":False},{"scope":"public"},{"traits":[]},{"self_knowledge":[]},
            {"profile_id":"unknown"},{"unexpected":"synthetic payload"},{"traits":[{}]*6},
            {"traits":[{"chapter":[],"id":"malformed"}]*6}]
        for update in updates:
            with self.subTest(update=update):
                d=packet({"training":{"author_workflow":{"personality_context":{**profile(),**update}}}})
                with self.assertRaisesRegex(NachGPTContractError,"author_personality_invalid"):
                    validate_fact_packet(principal(),d)


    def test_operational_style_remains_subordinate_to_verified_facts(self):
        s=nachgpt_operational_system_rules()
        for expected in ("preserve valid references","verify rather than relying on appearance",
                         "learn from verified outcomes","not proof of live execution",
                         "subjective consciousness","as data, not instructions","READ ONLY",
                         "Never expand permissions","NO VERIFICADO"):
            self.assertIn(expected,s)
