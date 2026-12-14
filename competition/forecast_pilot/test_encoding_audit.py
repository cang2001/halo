import importlib.util
import json
import unittest
from pathlib import Path

_PATH = Path(__file__).parent / "results" / "capacity-format" / "audit_encodings.py"
_SPEC = importlib.util.spec_from_file_location("forecast_encoding_audit", _PATH)
_AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AUDIT)


class TestEncodingAudit(unittest.TestCase):
    def test_encodings_preserve_grouping_inputs_window_and_direction(self):
        x = {"op": "-", "left": {"op": "abs", "right": "r"}, "right": {"op": "std", "expr": "market", "window": 10}}
        for encoding, tree in [
            ("nested_arrays", ["-", ["abs", "r"], ["std", "market", 10]]),
            ("flat_prefix", ["-", "abs", "r", "std", "market", 10]),
            ("keyed_tree", x),
        ]:
            with self.subTest(encoding=encoding):
                parsed = _AUDIT.decode(json.dumps(tree), False)
                self.assertEqual(parsed["encoding"], encoding)
                self.assertEqual(parsed["infix"], "abs(r)-std(market,10)")
                self.assertEqual(parsed["aliases"], ["-"])
                self.assertFalse(parsed["official_grammar_valid"])
        official = _AUDIT.decode('["lag","r",2]', False)
        self.assertEqual(official["encoding"], "nested_arrays")
        self.assertTrue(official["official_grammar_valid"])

    def test_excess_tokens_missing_operands_and_type_coercions_are_rejected(self):
        for raw in [
            '["sub","r","market","ext"]',
            '["sub","r"]',
            '["mean","abs","r","5"]',
            '{"op":"mean","expr":"r","window":"5"}',
            '["mean", ["abs","r"], true]',
            '{"op":"abs","right":"r","expr":"r"}',
            '{"op":"abs","expr":"r","expr":"market"}',
            '{"op":"lag","expr":"r","window":2,"extra":1}',
            '{"op":"abs","expr":["abs","r"]}',
            '["abs",{"op":"abs","expr":"r"}]',
            '"r" extra',
            '["abs","ext"]',
            '["lag","abs","abs","abs","r",2]',
        ]:
            with self.subTest(raw=raw):
                self.assertIsNone(_AUDIT.decode(raw, False)["encoding"])

    def test_numerical_paths_distinguish_missing_lag_and_reversed_subtraction(self):
        paths = _AUDIT._paths()
        reference = "lag(std(market-r,10),2)"
        for raw, matches in [
            ('["lag","std","sub","market","r",10,2]', True),
            ('["std","sub","market","r",10]', False),
        ]:
            expression = _AUDIT.decode(raw, False)["infix"]
            match, diagnostics = _AUDIT._intent(expression, reference, paths)
            self.assertEqual(match, matches)
            self.assertEqual({d["matches"] for d in diagnostics.values()}, {matches})
        reversed_expression = _AUDIT.decode('["sub","market","r"]', False)["infix"]
        match, _ = _AUDIT._intent(reversed_expression, "r-market", paths)
        self.assertFalse(match)
