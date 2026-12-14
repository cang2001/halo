import json
import unittest
from copy import deepcopy

from competition.forecast_pilot.selective_repair import apply_repairs, repair_plan


def _rows(*formulas):
    return [
        {"name": f"feature_{i}", "rationale": f"  Explanation for {i}. ", "formula": formula}
        for i, formula in enumerate(formulas, 1)
    ]


def _first(*formulas):
    return json.dumps({"features": _rows(*formulas)})


def _reply(*edits):
    return json.dumps({"repairs": list(edits)})


class TestSelectiveRepair(unittest.TestCase):
    def test_locks_and_metadata_survive_mixed_reply_in_both_interfaces(self):
        for interface, good, invalid, fixed, canonical in [
            ("typed", ["abs", "r"], ["log", "ext"], ["lag", "ext", 2], ["abs(r)", "lag(ext,2)"]),
            ("infix", " abs(r)  ", "log(ext)", "lag(ext, 2)", [" abs(r)  ", "lag(ext, 2)"]),
        ]:
            with self.subTest(interface=interface):
                original = _rows(good, invalid)
                original[1]["extra"] = {"annotation": ["preserved"]}
                plan = repair_plan(json.dumps({"features": original}), interface, True)
                self.assertEqual([s["first_valid"] for s in plan["slots"]], [True, False])
                self.assertIn("log", plan["feedback"])
                self.assertIn("Slot 1", plan["feedback"])
                self.assertIn("locked", plan["feedback"])
                saved = deepcopy(plan)
                result = apply_repairs(
                    plan,
                    _reply({"slot": 2, "formula": fixed}, {"slot": 77, "formula": "r"}, {"slot": 1, "formula": "r"}),
                    interface,
                    True,
                )
                self.assertTrue(result["all_valid"])
                locked, repaired = result["slots"]
                self.assertEqual([locked["origin"], repaired["origin"]], ["locked", "repaired"])
                self.assertEqual(locked["final"], original[0])
                self.assertEqual(repaired["final"], {**original[1], "formula": fixed})
                self.assertEqual(repaired["first"], original[1])
                self.assertEqual([r["formula"] for r in result["features"]], canonical)
                self.assertEqual(result["strict_features"], result["features"])
                self.assertIn("locked slot 1", " ".join(result["protocol_errors"]))
                self.assertIn("unknown slot 77", " ".join(result["protocol_errors"]))
                locked["first"]["formula"] = None
                self.assertEqual(locked["final"], original[0])
                self.assertEqual(plan, saved)

    def test_duplicate_or_nonformula_edits_are_local_to_the_affected_slot(self):
        plan = repair_plan(_first("log(r)", "zscore(market,1)"), "infix", False)
        good = {"slot": 2, "formula": "r - lag(r,3)"}
        invalid_entries = [
            _reply({"slot": 1, "formula": "r"}, good, {"slot": 1, "formula": "market"}),
            _reply({"slot": 1, "name": "changed", "formula": "r"}, good),
            _reply({"slot": 1, "rationale": "changed", "formula": "r"}, good),
            _reply({"slot": 1}, good),
            _reply({"slot": True, "formula": "r"}, good),
            '{"repairs":[{"slot":1,"formula":"r","formula":"market"},{"slot":2,"formula":"r - lag(r,3)"}]}',
        ]
        for reply in invalid_entries:
            with self.subTest(reply=reply):
                result = apply_repairs(plan, reply, "infix", False)
                self.assertEqual([s["origin"] for s in result["slots"]], ["unresolved", "repaired"])
                self.assertIsNone(result["slots"][0]["final"])
                self.assertFalse(result["all_valid"])
                self.assertTrue(result["protocol_errors"])
                self.assertEqual([r["name"] for r in result["features"]], ["feature_2"])
                self.assertEqual(result["strict_features"], [])

    def test_malformed_envelope_preserves_locked_rows_only(self):
        plan = repair_plan(_first("log(r)", "lag(market,2)"), "infix", False)
        for reply in [
            '{"repairs":[{"slot":1,"formula":"r"}',
            '{"repairs":[],"repairs":[{"slot":1,"formula":"r"}]}',
            '{"repairs":[{"slot":1,"formula":"r"}],"other":true}',
            '{"repairs":{}}',
            '{"keep":true}',
            "prose",
        ]:
            with self.subTest(reply=reply):
                result = apply_repairs(plan, reply, "infix", False)
                self.assertEqual([s["origin"] for s in result["slots"]], ["unresolved", "locked"])
                self.assertEqual(result["slots"][0]["first"]["formula"], "log(r)")
                self.assertIsNone(result["slots"][0]["final"])
                self.assertEqual(result["features"], [result["slots"][1]["first"]])
                self.assertEqual(result["strict_features"], [])
                self.assertIn("Malformed repair envelope", result["protocol_errors"][0])

    def test_synthetic_probe_rejects_a_wrong_replacement_and_preserves_initial_diagnostics(self):
        plan = repair_plan(_first(["log", "missing_baseline"], ["zscore", "market", 1]), "typed", False)
        self.assertIn("unsupported typed operator 'log'", plan["feedback"])
        self.assertIn("unknown input 'missing_baseline'", plan["feedback"])
        self.assertIn("zero standard deviation", plan["feedback"])
        result = apply_repairs(plan, _reply({"slot": 2, "formula": ["pow", "market", 2]}), "typed", False)
        self.assertEqual(result["features"], [])
        self.assertTrue(all(s["origin"] == "unresolved" and not s["final_valid"] for s in result["slots"]))
        self.assertIn("'pow'", result["slots"][1]["error"])
        self.assertEqual(result["slots"][1]["diagnostics"], plan["slots"][1]["diagnostics"])

    def test_original_envelope_requires_unambiguous_metadata_and_at_most_two_rows(self):
        good, other = _rows("r", "market")
        bad = [
            {"features": []},
            {"features": [good, other, _rows("ext")[0]]},
            {"features": [good, good]},
            {"features": [{**good, "name": "has spaces"}]},
            {"features": [{**good, "rationale": " "}]},
            {"features": [{"name": "missing", "rationale": "no formula"}]},
        ]
        texts = [json.dumps(value) for value in bad] + [
            '{"features":[{"name":"one","name":"two","formula":"r","rationale":"old"}]}',
            '{"features":[],"features":[]}',
            "broken {",
        ]
        for text in texts:
            with self.subTest(text=text), self.assertRaises(ValueError):
                repair_plan(text, "infix", False)

    def test_plan_integrity_and_no_call_for_an_all_valid_initial_draft(self):
        plan = repair_plan(_first(["mean", "r", 2], "market"), "typed", False)
        same = repair_plan(_first(["mean", "r", 2], "market"), "typed", False)
        self.assertEqual(plan, same)
        kept = apply_repairs(json.loads(json.dumps(plan)), None, "typed", False)
        self.assertTrue(kept["all_valid"])
        self.assertEqual(kept["protocol_errors"], [])
        self.assertEqual([s["origin"] for s in kept["slots"]], ["locked", "locked"])
        with self.assertRaisesRegex(ValueError, "changed|another"):
            apply_repairs(plan, None, "typed", True)
        for field, value in [("name", "edited"), ("rationale", "edited"), ("formula", "ext")]:
            modified = deepcopy(plan)
            modified["slots"][0]["first"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed"):
                apply_repairs(modified, None, "typed", False)
