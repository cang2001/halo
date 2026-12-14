"""Synthetic checks for held-out feature-set selection, reconstruction and clustered inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import domain_evaluation as ev
from competition.forecast_pilot.domain_data import DomainData


def _data(include_test, test_shift=0.0):
    rng = np.random.default_rng(9)
    n = 192
    x, v = rng.normal(size=(2, n))
    split = np.repeat(["train", "valid", "test"], [112, 40, 40])
    keep = rng.permutation(n)
    if not include_test:
        keep = keep[split[keep] != "test"]
    frame = pd.DataFrame({"x": x, "v": v}, index=pd.Index(101 + np.arange(n) * 7))
    y = pd.Series(3 * x * v + 0.2 * x + 0.1 * rng.normal(size=n) + test_shift * (split == "test"), index=frame.index)
    return DomainData(frame.iloc[keep], y.iloc[keep], split[keep], (np.arange(n) // 5)[keep])


def _bank():
    return {
        t: {
            "codex": [["missing(x)", "4 - x", "x*v"], ["sq(x)"]],
            "qwen": [["x", "2"], ["unknown"]],
            "qwen_demo": [["x*v", "2*(x*v)", "1"], []],
        }
        for t in ev.TASKS
    }


class DomainEvaluationTests(TestCase):
    def test_training_only_screen_and_bike_basis(self):
        x = np.arange(30, dtype=float)
        frame = pd.DataFrame(
            {
                "x": x,
                "alias": 5 - x,
                "constant": 4.0,
                "hour": np.tile([6, 7, 8], 10),
                "dow": np.tile([1, 2], 15),
                "month": np.repeat([4, 5], [24, 6]),
                "flag": x % 2,
            }
        )
        frame.loc[24:, "alias"] *= -2
        columns = ev._Columns(frame, 24, "bike")
        self.assertNotIn("raw/alias", columns.raw)
        self.assertNotIn("raw/constant", columns.raw)
        self.assertIn("category/hour=7", columns.raw)
        self.assertNotIn("category/month=5", columns.values)
        self.assertIn("product/category/hour=7/flag", columns.full)
        _, audit = columns.proposal(columns.raw, ["x*hour", "-2*x*hour + 5", "log(-1)", "bad(x)"])
        self.assertEqual((audit["n_offered"], audit["n_compiled"], audit["n_retained"]), (4, 3, 1))
        self.assertTrue(audit["formulas"][1]["reason"].startswith("affine_duplicate:"))
        self.assertEqual(audit["formulas"][2]["reason"], "constant")
        self.assertFalse(audit["formulas"][3]["compiled"])

    def test_forward_selects_incremental_interaction(self):
        d = _data(False)
        x, y, _, n, _, _ = ev._partition(d, False)
        cols = ev._Columns(x, n, "concrete")
        rank = cols.forward(y[:n])
        # The fixture plants x*v in the target. After accounting for raw x and v, their product should enter first.
        self.assertEqual(rank[0], "product/x/v")
        self.assertLessEqual(len(rank), 3)
        self.assertEqual(len(rank), len(set(rank)))
        self.assertEqual(cols.forward(np.full(n, 0.2)), [])

    def test_cluster_ratio_is_row_weighted_and_paired(self):
        groups = np.array(["b", "b", "b", "a", "c", "c"])
        losses = pd.DataFrame({"a": [2, 2, 2, 8, 3, 0], "b": [4, 1, 1, 1, 6, 0], "zero": np.zeros(6)})
        plans = [("a", "b"), ("b", "b"), ("a", "zero"), ("zero", "b")]
        result = ev._comparisons(losses, groups, plans, draws=303, seed=401)
        draws = np.random.default_rng(401).integers(3, size=(303, 3))
        values = []
        for draw in draws:
            idx = np.concatenate([np.flatnonzero(groups == ["b", "a", "c"][j]) for j in draw])
            values.append(1 - losses.a.to_numpy()[idx].sum() / losses.b.to_numpy()[idx].sum())
        expected = 1 - losses.a.sum() / losses.b.sum()
        self.assertAlmostEqual(result["a_vs_b"]["gain"], expected)
        np.testing.assert_allclose(
            [result["a_vs_b"][k] for k in ("lower", "upper")], np.quantile(values, [0.025, 0.975])
        )
        self.assertEqual(result["b_vs_b"]["lower"], 0)
        self.assertEqual(result["zero_vs_b"]["upper"], 1)
        self.assertIsNone(result["a_vs_zero"]["gain"])
        self.assertEqual(result["a_vs_zero"]["undefined_draws"], 303)
        self.assertIsNone(ev._comparisons(losses, np.ones(6), plans, draws=5)["a_vs_b"]["lower"])

    def test_frozen_choice_predictions_digests_and_fallback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            bank = path / "bank.json"
            bank.write_text(json.dumps(_bank()))
            shift = 0
            with patch.object(
                ev, "load_domain", side_effect=lambda t, c, include_test: _data(include_test, shift)
            ) as loader:
                frozen = ev.validate(path, bank, path)
                self.assertEqual([c.kwargs for c in loader.call_args_list], [{"include_test": False}] * 3)
                task = frozen["payload"]["tasks"]["concrete"]
                self.assertEqual(task["methods"]["codex"]["selected_set"], 0)
                self.assertTrue(task["methods"]["qwen"]["raw_fallback"])
                self.assertEqual(task["methods"]["qwen_demo"]["n_retained"], 1)
                self.assertEqual(task["methods"]["full_plus_codex"]["n_retained"], 0)
                self.assertEqual(task["forward_order"][0], "product/x/v")
                pick = task["methods"]["selection"]["selected_prefix"]
                self.assertEqual(pick, np.argmin(task["prefix_mse"]))
                result = ev.score_test(path, path / "selection.json", path / "test")
                output = pd.read_csv(path / "test/concrete-predictions.csv.gz")
                genuine = _data(True)
                np.testing.assert_array_equal(output.row_id, genuine.features.index[genuine.split == "test"])
                np.testing.assert_allclose(output.target, genuine.target[genuine.split == "test"])
                np.testing.assert_allclose(output.raw, output.qwen)
                np.testing.assert_allclose(output.full, output.full_plus_codex)
                self.assertEqual(result["tasks"]["concrete"]["methods"]["codex"]["n_active_formulas"], 1)
                np.testing.assert_allclose(
                    result["tasks"]["concrete"]["methods"]["selection"]["mse"],
                    ((output.target - output.selection) ** 2).mean(),
                )
                self.assertEqual(result["summary"]["codex_vs_qwen"]["gain_at_least_10pct_and_lower_positive"], 3)
                shift = 100
                ev.score_test(path, path / "selection.json", path / "changed")
                perturbed = pd.read_csv(path / "changed/concrete-predictions.csv.gz")
                np.testing.assert_allclose(perturbed.drop(columns="target"), output.drop(columns="target"))
                frozen["payload"]["tasks"]["bike"]["methods"]["codex"]["alpha_ratio"] = 0.1
                (path / "bad.json").write_text(json.dumps(frozen))
                with self.assertRaisesRegex(ValueError, "receipt"):
                    ev.score_test(path, path / "bad.json", path)

    def test_bad_partitions_or_set_budgets_fail_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "partitions"):
            ev._partition(_data(True), False)
        bad = _bank()["bike"]
        bad["qwen"] = [["1", "2", "3", "4"], []]
        with self.assertRaisesRegex(ValueError, "at most three"):
            ev._check_sets(bad)

    def test_empty_whole_set_can_win_against_a_nonempty_set(self):
        data = _data(False)
        x, v = data.features.x, data.features.v
        y = x + np.where(data.split == "train", 1.5, -2.0) * x * v
        data = DomainData(data.features, y, data.split, data.groups)
        bank = {a: [["x*v"], []] for a in ev.ARMS}
        bank["qwen"] = [["x"], ["bogus(x)"]]
        with threadpool_limits(limits=1):
            task = ev._select_task("concrete", data, bank)
        self.assertEqual(task["methods"]["codex"]["selected_set"], 1)
        self.assertTrue(task["methods"]["codex"]["raw_fallback"])
        self.assertEqual(task["methods"]["codex"]["validation_mse"], task["methods"]["raw"]["validation_mse"])
        self.assertEqual(task["methods"]["qwen"]["selected_set"], 0)
        self.assertEqual(task["methods"]["qwen"]["n_compiled"], 1)

    def test_pretest_digest_uses_ids_and_values_across_storage_units(self):
        dates = pd.date_range("2012-01-01", periods=3, freq="h")
        x = pd.DataFrame({"a": [0, 1, 2]}, index=dates)
        y, split, groups = np.arange(3), ["train", "train", "valid"], np.array([0, 0, 1])
        reference = ev._pretest_digest(x, y, split, groups)
        equivalent = x.astype(">f8")
        equivalent.index = dates.as_unit("us")
        self.assertEqual(reference, ev._pretest_digest(equivalent, y.astype(">f8"), split, groups.astype(str)))
        self.assertNotEqual(reference, ev._pretest_digest(x, y + 1, split, groups))
        self.assertNotEqual(reference, ev._pretest_digest(x, y, split, groups + 1))


if __name__ == "__main__":
    main()
