import json
import unittest

import numpy as np
import pandas as pd

from competition.forecast_pilot.formula_formats import check_proposal, normalize_proposal
from competition.forecast_pilot.sources import formula


def _row(expression, name="signal"):
    return {"name": name, "formula": expression, "rationale": "Uses the observed series."}


def _completion(*rows):
    return json.dumps({"features": list(rows)})


class TestFormulaFormats(unittest.TestCase):
    def test_typed_operator_precedence_and_window_parity(self):
        r = pd.Series([1.0, 4.0, -2.0, 8.0, 0.0, -0.5])
        inputs = {"r": r, "market": r.shift(1) + 3, "ext": r + 20}
        pairs = [
            (["add", "r", ["mul", "market", -3]], "r + market * -3"),
            (["mul", ["add", "r", "market"], "ext"], "(r + market) * ext"),
            (["sub", "r", ["sub", "market", "ext"]], "r - (market - ext)"),
            (["div", "r", ["div", "market", "ext"]], "r / (market / ext)"),
            (["neg", ["pos", ["sub", "r", "market"]]], "-(r - market)"),
            (["abs", ["neg", "r"]], "abs(-r)"),
            (["logabs", ["add", "r", 0.25]], "logabs(r + 0.25)"),
            (["div", ["mean", "r", 3], ["std", "market", 2]], "mean(r,3) / std(market,2)"),
            *(([op, "r", 3], f"{op}(r,3)") for op in ("lag", "mean", "min", "max", "std", "zscore")),
        ]
        for tree, infix in pairs:
            with self.subTest(infix=infix):
                compiled = normalize_proposal(_completion(_row(tree)), "typed")[0]["formula"]
                np.testing.assert_allclose(formula(compiled, inputs), formula(infix, inputs), equal_nan=True)

    def test_common_envelope_and_duplicate_rules(self):
        for mode, expr in [("infix", "lag(r,2)"), ("typed", ["lag", "r", 2])]:
            with self.subTest(mode=mode):
                rows = [_row(expr, "first"), _row(expr, "second")]
                content = "```json\n" + _completion(*rows) + "\n```"
                result = check_proposal(content, mode, False)
                self.assertTrue(result["valid"])
                self.assertIsNone(result["error"])
                self.assertEqual([row["formula"] for row in result["features"]], ["lag(r,2)"] * 2)
                for invalid in [
                    _completion(),
                    _completion(*rows, _row(expr, "third")),
                    _completion(rows[0], rows[0]),
                    _completion(_row(expr, "invalid name")),
                    _completion(dict(rows[0], rationale="")),
                    "Proposal: " + _completion(rows[0]),
                ]:
                    self.assertFalse(check_proposal(invalid, mode, False)["valid"])

    def test_probe_is_target_free_and_rejects_undefined_or_constant_formulas(self):
        for mode, expressions in [
            ("infix", ["std(r,1)", "zscore(r,1)", "r - r", "r / 0"]),
            ("typed", [["std", "r", 1], ["zscore", "r", 1], ["sub", "r", "r"], ["div", "r", 0]]),
        ]:
            for expression in expressions:
                with self.subTest(mode=mode, expression=expression):
                    raw = _completion(_row(expression))
                    self.assertEqual(len(normalize_proposal(raw, mode)), 1)
                    result = check_proposal(raw, mode, True)
                    self.assertFalse(result["valid"])
                    self.assertTrue(result["error"])
                    self.assertEqual(result["features"], [])
        for mode in ("infix", "typed"):
            raw = _completion(_row("ext"))
            self.assertFalse(check_proposal(raw, mode, False)["valid"])
            accepted = check_proposal(raw, mode, True)
            self.assertEqual(accepted, check_proposal(raw, mode, True))
            self.assertTrue(accepted["valid"])
            json.dumps(accepted, allow_nan=False)

    def test_typed_leaves_arities_and_window_limits(self):
        for tree in [
            "lag(r,3)",
            "baseline_residual",
            ["lag", "r", -1],
            ["lag", "market", 121],
            ["std", "r", True],
            ["mean", "r", 3.0],
            ["mean", "r", ["add", 1, 2]],
            ["max", "r"],
            ["abs", "r", 1],
            ["div", "r"],
            ["unknown", "r"],
            ["add", "r", 1_000_001],
            ["mul", "r", float("inf")],
            ["sub", "r", float("nan")],
            ["add", "r", True],
            {"op": "abs", "arg": "r"},
            [["abs"], "r"],
        ]:
            with self.subTest(tree=tree), self.assertRaises(ValueError):
                normalize_proposal(_completion(_row(tree)), "typed")

    def test_probe_accepts_longest_supported_history_and_rejects_oversized_trees(self):
        tree = "r"
        infix = "r"
        for _ in range(19):
            tree = ["lag", tree, 120]
            infix = f"lag({infix},120)"
        for mode, accepted, rejected in [("typed", tree, ["lag", tree, 120]), ("infix", infix, f"lag({infix},120)")]:
            with self.subTest(mode=mode):
                self.assertTrue(check_proposal(_completion(_row(accepted)), mode, False)["valid"])
                self.assertFalse(check_proposal(_completion(_row(rejected)), mode, False)["valid"])
