"""Synthetic tests for the classical ceiling: expression search, solver agreement, candidate fits and frozen refits."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import ceiling_study as study
from competition.forecast_pilot import suite_evaluation as suite
from competition.forecast_pilot.ceiling import (
    GRIDS,
    _lasso_predictions,
    basis_columns,
    classical_predictions,
    expression_pool,
)
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.domain_evaluation import RATIOS, _Columns, _lasso
from competition.forecast_pilot.domain_formulas import compile_feature


def _planted(test, *, n=240, seed=5):
    """Return grouped rows whose target is a sixth power of ``speed`` divided by ``shape``, plus noise."""
    rng = np.random.default_rng(seed)
    split = np.repeat(["train", "valid", "test"], [n // 2, n // 4, n // 4])
    frame = pd.DataFrame(
        {
            "speed": rng.uniform(0.1, 0.5, len(split)),
            "shape": rng.uniform(0.5, 0.7, len(split)),
            "noise_input": rng.normal(size=len(split)),
            "flag": rng.integers(0, 2, len(split)).astype(float),
        }
    )
    target = pd.Series(4000 * frame.speed**6 / frame["shape"] + 0.01 * rng.normal(size=len(split)))
    keep = np.ones(len(split), dtype=bool) if test else split != "test"
    groups = np.arange(len(split)) // 4
    return DomainData(frame[keep], target[keep], split[keep], groups[keep])


class CeilingTests(TestCase):
    def test_power_formulas_match_hand_computed_values(self):
        frame = pd.DataFrame({"f": [0.5, 2.0, 3.0]})
        np.testing.assert_allclose(compile_feature("sq(f)*sq(sq(f))", frame), frame.f**6)
        np.testing.assert_allclose(compile_feature("f*sq(sq(f))", frame), frame.f**5)

    def test_pool_respects_each_field_domain(self):
        frame = pd.DataFrame(
            {"pos": [1.0, 2.0, 3.0, 4.0], "mixed": [-1.0, 0.0, 2.0, 3.0], "bin": [0.0, 1.0, 0.0, 1.0]}
        )
        y = np.array([1.0, 2.0, 2.5, 4.0])
        pool = expression_pool(frame, 4, y, [])
        self.assertIn("log(pos)", pool)
        self.assertIn("1/pos", pool)
        self.assertNotIn("log(mixed)", pool)
        self.assertIn("abs(mixed)", pool)
        self.assertFalse(any(f.startswith(("sq(bin", "log(bin")) for f in pool))
        # A bare input is a product factor only: the raw predictors already carry it.
        self.assertNotIn("pos", pool)
        self.assertTrue(all("*" in f for f in pool if f.startswith("(")))

    def test_search_recovers_a_planted_power_law(self):
        data = _planted(False)
        frame, y, _, n, _, _ = suite._partition(data, False)
        cols = _Columns(frame, n, "synthetic")
        sets = study.search_sets(cols, frame, y[:n])
        self.assertEqual(sets[0][0], "(sq(speed)*sq(sq(speed)))*(1/shape)")
        self.assertLessEqual(max(map(len, sets)), 3)

    def test_default_forward_is_unchanged_by_the_new_arguments(self):
        data = _planted(False)
        frame, y, _, n, _, _ = suite._partition(data, False)
        cols = _Columns(frame, n, "synthetic")
        self.assertEqual(
            cols.forward(y[:n]), cols.forward(y[:n], candidates=cols.full[len(cols.raw) :], base=cols.raw)
        )

    def test_coordinate_descent_agrees_with_the_certified_path(self):
        data = _planted(False)
        frame, y, _, n, _, _ = suite._partition(data, False)
        cols = _Columns(frame, n, "synthetic")
        certified, _ = _lasso(cols, cols.raw, y, n, RATIOS)
        descent = _lasso_predictions(cols.matrix(cols.raw), y, n, RATIOS)
        np.testing.assert_allclose(descent, certified, rtol=1e-5, atol=1e-6 * np.abs(y).max())

    def test_basis_sizes_count_continuous_and_binary_columns(self):
        z = np.column_stack([np.arange(6.0), np.arange(6.0) ** 2, np.arange(6.0) % 3, np.arange(6.0) % 2])
        # Three continuous inputs: 9 polynomial terms of degree <= 2, plus the binary input.
        self.assertEqual(basis_columns("poly", {"degree": 2}, z, 6), 10)
        # 3 * (4 + 1) spline columns, one binary input and six pairwise products.
        self.assertEqual(basis_columns("spline", {"knots": 4}, z, 6), 22)

    def test_every_candidate_kind_is_deterministic_and_shaped(self):
        data = _planted(False)
        frame, y, _, n, _, _ = suite._partition(data, False)
        matrix = _Columns(frame, n, "synthetic").matrix(_Columns(frame, n, "synthetic").raw)
        for kind, grid in GRIDS.items():
            first, _ = classical_predictions(kind, grid[0], matrix, y, n, RATIOS, 7)
            again, _ = classical_predictions(kind, grid[0], matrix, y, n, RATIOS, 7)
            np.testing.assert_array_equal(first, again)
            expected = (len(y) - n, len(RATIOS)) if kind in ("poly", "spline") else (len(y) - n,)
            self.assertEqual(first.shape, expected, kind)
            self.assertTrue(np.isfinite(first).all(), kind)

    def test_neural_network_fits_a_training_set_too_small_for_early_stopping(self):
        data = _planted(False, n=16)
        frame, y, _, n, _, _ = suite._partition(data, False)
        matrix = _Columns(frame, n, "synthetic").matrix(_Columns(frame, n, "synthetic").raw)
        self.assertLess(n, 50)
        prediction, _ = classical_predictions("mlp", GRIDS["mlp"][0], matrix, y, n, RATIOS, 7)
        self.assertTrue(np.isfinite(prediction).all())

    def test_family_size_widens_only_the_familywise_interval(self):
        groups = np.repeat(np.arange(8), 3)
        losses = pd.DataFrame({"a": np.linspace(1, 2, 24), "b": np.linspace(1.5, 2.2, 24)})
        default = suite._cluster_intervals(losses, groups, [("a", "b")], draws=400, seed=3)[("a", "b")]
        wider = suite._cluster_intervals(losses, groups, [("a", "b")], draws=400, seed=3, family=13)[("a", "b")]
        self.assertEqual(default["lower"], wider["lower"])
        self.assertLessEqual(wider["familywise_lower"], default["familywise_lower"])

    def test_locked_choices_refit_on_test_and_beat_a_linear_champion(self):
        bank = {"codex": [["sq(speed)*sq(sq(speed))/shape"], []], "qwen": [["speed"], ["x_missing"]]}
        with threadpool_limits(limits=1):
            lock = study._select_task("synthetic", _planted(False), bank)
            self.assertEqual(lock["candidates"]["qwen_2_raw"]["n_retained"], 0)
            self.assertIn(lock["methods"]["strong_champion"], lock["candidates"])
            for policy in ("codex_policy", "qwen_policy"):
                chosen = lock["candidates"][lock["methods"][policy]]
                strong = lock["candidates"][lock["methods"]["strong_champion"]]
                self.assertLessEqual(chosen["validation_mse"], strong["validation_mse"])
            with TemporaryDirectory() as tmp:
                result = study._score_task("synthetic", _planted(True), lock, Path(tmp))
        codex = result["methods"]["codex_plan"]
        self.assertEqual(codex["active_formulas"], ["sq(speed)*sq(sq(speed))/shape"])
        raw_mse = result["methods"]["classical_champion"]["mse"]
        self.assertLess(codex["mse"], raw_mse)
        self.assertEqual(result["n_groups"], 15)


if __name__ == "__main__":
    main()
