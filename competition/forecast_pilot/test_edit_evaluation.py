"""Synthetic comparisons for whole-source removal, immutable formulas and conditional deletion effects."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import edit_evaluation as ev
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.domain_formulas import compile_feature, standardize_column


def _fixture(include_test, shift=0.0, *, linear=False):
    rng = np.random.default_rng(56)
    split = np.repeat(["train", "valid", "test"], [185, 85, 70])
    n = len(split)
    x, v, s = rng.normal(size=(3, n))
    idx = pd.Index(800 + np.arange(n) * 7)
    frame = pd.DataFrame({"x": x, "v": v, "s": s}, index=idx)
    y = x if linear else 5 * x * v + np.where(split == "train", 3.0, -1.25) * s + rng.normal(scale=0.05, size=n)
    y = pd.Series(y + (split == "test") * shift, index=idx)
    order = rng.permutation(n)
    if not include_test:
        order = order[split[order] != "test"]
    return DomainData(frame.iloc[order], y.iloc[order], split[order], (np.arange(n) // 5)[order])


def _sets():
    return {
        "add": [[["add", "x*v"]], [["drop", "x"]]],
        "edit": [[["drop", "s"], ["add", "x*v"]], [["replace", "v", "sq(v)"]]],
    }


class EditEvaluationTests(TestCase):
    def test_calendar_cascade_and_replacement_reads_original(self):
        rng = np.random.default_rng(12)
        n = 105
        frame = pd.DataFrame(
            {
                "hour": np.arange(n) % 5,
                "dow": np.arange(n) // 5 % 7,
                "month": np.arange(n) // 10 + 1,
                "workday": rng.integers(0, 2, n),
                "rain": rng.uniform(size=n),
            }
        )
        expr = "sin(hour + rain)"
        for task in ("bike", "seoul"):
            rich = ev._basis(frame, 75, task, "full", [])
            self.assertIn("category/hour=3", rich.raw)
            self.assertIn("product/category/hour=3/workday", rich.full)
            for basis in ev.BASES:
                cols = ev._basis(frame, 75, task, basis, ["hour"])
                names, audit = ev._design(cols, basis, ["hour"], [expr])
                self.assertFalse(any("hour" in k for k in names if not k.startswith("formula/")))
                self.assertIn("category/dow=4", names)
                self.assertEqual(audit["removed_still_read"], ["hour"])
                self.assertEqual(audit["retained_formulas"], [expr])
                expected, _ = standardize_column(compile_feature(expr, frame), 75)
                np.testing.assert_array_equal(cols.values[f"formula/{expr}"], expected)
                _, mask = ev._design(cols, basis, ["hour"], [])
                self.assertEqual(mask["removed_no_longer_required"], ["hour"])
                self.assertNotIn("hour", mask["construction_inputs"])
                self.assertLess(mask["n_columns"], len(rich.full if basis == "full" else rich.raw))

    def test_removed_affine_source_allows_surviving_alias(self):
        frame = pd.DataFrame({"x": np.arange(30, dtype=float)})
        frame["copy"] = 2 - frame.x
        frame.loc[20:, "copy"] = 5.0
        for basis in ev.BASES:
            before = ev._basis(frame, 20, "concrete", basis, [])
            after = ev._basis(frame, 20, "concrete", basis, ["x"])
            self.assertNotIn("raw/copy", before.raw)
            self.assertIn("raw/copy", after.raw)
            _, fields = ev._design(after, basis, ["x"], [])
            self.assertEqual(fields["construction_inputs"], ["copy"])

    def test_backward_ols_intercept_and_tie_order(self):
        rng = np.random.default_rng(154)
        frame = pd.DataFrame(rng.normal(size=(150, 3)), columns=["x", "first_noise", "second_noise"])
        order, rounds = ev._backward(frame, 101.0 + 2 * frame.x.to_numpy(), "concrete")
        self.assertEqual(order, ["first_noise", "second_noise", "x"])
        self.assertLess(rounds[0]["first_noise"], 1e-18)
        self.assertGreater(rounds[0]["x"], 100)

    def test_identity_and_submitted_only_control_are_distinct(self):
        data = _fixture(False, linear=True)
        bank = {"add": [[], None], "edit": [[["drop", "x"]], [["replace", "x", "sq(x)"]]]}
        with threadpool_limits(limits=1):
            selected = ev._select_task("concrete", data, bank)
            with TemporaryDirectory() as tmp:
                report = ev._score_task("concrete", _fixture(True, linear=True), selected, Path(tmp))
                archive = pd.read_csv(Path(tmp) / report["predictions_file"])
                for basis in ev.BASES:
                    methods = selected["bases"][basis]["methods"]
                    self.assertEqual(methods["edit"]["selected_plan"], "identity")
                    self.assertIn(methods["proposed_edit"]["selected_plan"], {"edit_17", "edit_83"})
                    for m in ("keep", "mask", "edit"):
                        np.testing.assert_array_equal(archive[f"{basis}_{m}"], archive[f"{basis}_baseline"])
                    self.assertEqual(methods["proposed_edit"]["removed"], ["x"])
                    self.assertNotEqual(methods["proposed_edit"]["columns"], methods["baseline"]["columns"])
                    self.assertEqual(methods["proposed_keep"]["formulas"], methods["proposed_edit"]["formulas"])
                    self.assertEqual(methods["proposed_mask"]["removed"], methods["proposed_edit"]["removed"])
                    self.assertEqual(report["bases"][basis]["comparisons"]["edit_vs_keep"]["gain"], 0)
        self.assertFalse(selected["attempts"]["add_83"]["valid"])

    def test_locked_controls_and_archived_predictions_for_all_tasks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            proposal_path = root / "bank.json"
            proposal_path.write_text(json.dumps({task: _sets() for task in ev.TASKS}))
            shift = 0.0
            with patch.object(
                ev, "load_domain", side_effect=lambda task, cache, include_test: _fixture(include_test, shift)
            ) as loader:
                lock = ev.validate(root, proposal_path, root)
                self.assertEqual([a.kwargs for a in loader.call_args_list], [{"include_test": False}] * 4)
                fixture = _fixture(True)
                score = ev.score_test(root, root / "selection.json", root / "out")
                self.assertEqual(
                    score["primary"]["gain"],
                    score["tasks"]["seoul"]["bases"]["raw"]["comparisons"]["edit_vs_keep"]["gain"],
                )
                for task, entry in score["tasks"].items():
                    panel = pd.read_csv(root / "out" / entry["predictions_file"])
                    np.testing.assert_array_equal(panel.row_id, fixture.features.index[fixture.split == "test"])
                    np.testing.assert_allclose(panel.target, fixture.target[fixture.split == "test"])
                    prepared = lock["payload"]["tasks"][task]
                    self.assertFalse(prepared["attempts"]["add_83"]["valid"])
                    self.assertEqual(prepared["attempts"]["add_83"]["submitted"], [["drop", "x"]])
                    for basis in ev.BASES:
                        methods = prepared["bases"][basis]["methods"]
                        self.assertEqual(methods["edit"]["selected_plan"], "edit_17")
                        self.assertEqual(methods["edit"]["removed"], methods["mask"]["removed"])
                        self.assertEqual(methods["edit"]["formulas"], methods["keep"]["formulas"])
                        self.assertEqual(methods["keep"]["removed"], [])
                        self.assertEqual(methods["mask"]["formulas"], [])
                        self.assertLess(methods["edit"]["n_columns"], methods["keep"]["n_columns"])
                        self.assertNotIn("s", methods["edit"]["construction_inputs"])
                        mses = ((panel[[f"{basis}_edit", f"{basis}_keep"]].sub(panel.target, axis=0)) ** 2).mean()
                        comparison = entry["bases"][basis]["comparisons"]["edit_vs_keep"]
                        self.assertAlmostEqual(comparison["gain"], 1 - mses.iloc[0] / mses.iloc[1])
                    self.assertEqual(prepared["bases"]["full"]["methods"]["edit"]["retained_formulas"], [])
                    self.assertEqual(prepared["bases"]["raw"]["methods"]["edit"]["retained_formulas"], ["x*v"])
                shift = 1000.0
                ev.score_test(root, root / "selection.json", root / "perturbed")
                a = pd.read_csv(root / "out/seoul-predictions.csv.gz")
                b = pd.read_csv(root / "perturbed/seoul-predictions.csv.gz")
                np.testing.assert_array_equal(a.drop(columns="target"), b.drop(columns="target"))
                np.testing.assert_allclose(a.target + 1000, b.target)
                lock["payload"]["tasks"]["seoul"]["n_train"] += 1
                invalid = root / "tampered.json"
                invalid.write_text(json.dumps(lock))
                with self.assertRaisesRegex(ValueError, "receipt"):
                    ev.score_test(root, invalid, root)


if __name__ == "__main__":
    main()
