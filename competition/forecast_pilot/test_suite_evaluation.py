"""Synthetic tests for validation-only policy decisions, formula screening and familywise paired inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import suite_evaluation as ev
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.domain_formulas import compile_feature


def _data(test, *, time=False, shift=0.0):
    rng = np.random.default_rng(123)
    split = np.repeat(["train", "valid", "test"], [150, 62, 62])
    n = len(split)
    x, v = rng.uniform(-2, 2, size=(2, n))
    idx = pd.Index(300 + 7 * np.arange(n))
    frame = pd.DataFrame({"x": x, "v": v}, index=idx)
    noise = rng.normal(size=n)
    y = x + np.where(split == "train", 0.5, 0.001) * noise if time else 7 * np.sin(7 * x + 4 * v) + 0.05 * noise
    target = pd.Series(y + shift * (split == "test"), index=idx)
    order = rng.permutation(n)
    if not test:
        order = order[split[order] != "test"]
    return DomainData(frame.iloc[order], target.iloc[order], split[order], (np.arange(n) // 5)[order])


def _bank():
    return {
        "qwen": [["unknown", "-2*x", "sin(7*x+4*v)"], ["x*v"]],
        "conditioned": [["wrong()"], []],
        "codex": [["sq(x)"], ["v+2"]],
    }


class SuiteEvaluationTests(TestCase):
    def test_same_draws_both_intervals_against_row_level_resampling(self):
        groups = np.array(["b", "a", "b", "b", "c", "a", "d"])
        x = pd.DataFrame({"a": [1, 3, 2, 0, 5, 3, 8], "b": [2, 7, 2, 1, 2, 1, 3], "zero": np.zeros(7)})
        pairs = [("a", "b"), ("b", "b"), ("a", "zero"), ("zero", "b")]
        out = ev._cluster_intervals(x, groups, pairs, draws=503, seed=208)
        draws = np.random.default_rng(208).integers(4, size=(503, 4))
        gains = []
        for draw in draws:
            rows = np.concatenate([np.flatnonzero(groups == ["b", "a", "c", "d"][i]) for i in draw])
            gains.append(1 - x.a.to_numpy()[rows].sum() / x.b.to_numpy()[rows].sum())
        pred = out["a", "b"]
        self.assertAlmostEqual(pred["gain"], 1 - x.a.sum() / x.b.sum())
        np.testing.assert_allclose(
            [pred[k] for k in ("lower", "upper", "familywise_lower", "familywise_upper")],
            np.quantile(gains, [0.025, 0.975, 0.0025, 0.9975]),
        )
        self.assertEqual(out["b", "b"]["familywise_upper"], 0)
        self.assertEqual(out["zero", "b"]["familywise_lower"], 1)
        self.assertEqual(out["a", "zero"]["undefined_draws"], 503)
        self.assertIsNone(out["a", "zero"]["gain"])
        with self.assertRaisesRegex(ValueError, "finite squared losses"):
            ev._cluster_intervals(x, [None] * 7, pairs)

    def test_fixed_ties_and_allowed_fallbacks(self):
        candidates = {k: {"validation_mse": 1.0} for k in ("naive_x", "raw", "greedy", "full", "hgb")}
        for a in ev.ARMS:
            for b in ev.BASES:
                for s in (17, 83):
                    candidates[f"{a}_{s}_{b}"] = {"validation_mse": 1.0, "arm": a, "basis": b}
        winners = ev._policies(candidates, ["naive_x"])
        self.assertEqual(winners["qwen_policy"], "naive_x")
        self.assertEqual(winners["qwen_parent_basis"], "naive_x")
        self.assertEqual(winners["qwen_lasso_policy"], "raw")
        self.assertEqual(winners["qwen_submitted"], "qwen_17_raw")
        candidates["conditioned_83_full"]["validation_mse"] = 0.8
        candidates["codex_17_raw"]["validation_mse"] = 0.7
        winners = ev._policies(candidates, ["naive_x"])
        self.assertEqual(winners["qwen_policy"], "conditioned_83_full")
        self.assertEqual(winners["qwen_parent_basis"], "full")
        self.assertEqual(winners["qwen_raw_policy"], "raw")
        self.assertEqual(winners["codex_policy"], "codex_17_raw")

    def test_material_gain_requires_an_active_formula_and_an_adjusted_interval(self):
        stats = {"gain": 0.15, "lower": 0.02, "familywise_lower": -0.02}
        self.assertTrue(ev._gates(stats, True)["material_at_95"])
        self.assertFalse(ev._gates(stats, True)["viable"])
        stats["familywise_lower"] = 0.01
        self.assertFalse(ev._gates(stats, False)["viable"])
        self.assertTrue(ev._gates(stats, True)["viable"])
        stats["gain"] = 0.50
        self.assertTrue(ev._gates(stats, True)["halved_mse"])

    def test_formula_slots_counts_and_classical_duplicate(self):
        with threadpool_limits(limits=1):
            lock = ev._select_task("auto", _data(False), _bank(), [])
        model = lock["candidates"]["qwen_17_raw"]
        self.assertEqual((model["n_compiled"], model["n_retained"]), (2, 1))
        self.assertFalse(model["formula_checks"][0]["compiled"])
        self.assertTrue(model["formula_checks"][1]["reason"].startswith("affine_duplicate:"))
        self.assertIsNone(model["formula_checks"][2]["reason"])
        self.assertEqual(lock["candidates"]["qwen_83_full"]["n_retained"], 0)
        self.assertEqual(
            lock["candidates"]["qwen_83_full"]["validation_mse"], lock["candidates"]["full"]["validation_mse"]
        )
        self.assertEqual(len(lock["candidates"]["greedy"]["generic"]), np.argmin(lock["prefix_mse"]))

    def test_standardized_formula_weights_include_zero_and_match_independent_fit(self):
        expressions = ["sin(7*x+4*v)", "cos(x*v)", "sq(x)"]
        bank = _bank()
        bank["qwen"][0] = expressions
        with threadpool_limits(limits=1):
            lock = ev._select_task("auto", _data(False), bank, [])
            original = lock["candidates"]["qwen_17_raw"]
            for label, ratio in (("weak", 0.03), ("intercept", 1.0)):
                lock["candidates"][label] = {**original, "alpha_ratio": ratio}
            lock["methods"] = {k: k for k in ("weak", "intercept", "raw", "hgb")}
            frame, y, _, n, dev, _ = ev._partition(_data(True), True)
            _, methods, _ = ev._fit_selected("auto", frame, y, n, dev, lock)
        train = frame.iloc[:dev]
        x = np.column_stack([train.x, train.v, *(compile_feature(f, train) for f in expressions)])
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        z = (y[:dev] - y[:dev].mean()) / y[:dev].std()
        alpha = 0.03 * np.max(np.abs(x.T @ z)) / dev
        reference = Lasso(alpha=alpha, fit_intercept=False, tol=1e-13, max_iter=100_000).fit(x, z)
        self.assertEqual(list(methods["weak"]["formula_coefficients"]), expressions)
        np.testing.assert_allclose(
            list(methods["weak"]["formula_coefficients"].values()), reference.coef_[2:], rtol=1e-5, atol=1e-8
        )
        self.assertEqual(methods["intercept"]["formula_coefficients"], dict.fromkeys(expressions, 0.0))
        for method in ("raw", "hgb"):
            self.assertEqual(methods[method]["formula_coefficients"], {})

    def test_fixture_replays_ten_tasks_and_heldout_targets_cannot_select_models(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            bank = path / "bank.json"
            bank.write_text(json.dumps({t: _bank() for t in ev.TASKS}))
            cards = {t: {"naive": ["x"] if t == "traffic" else []} for t in ev.TASKS}
            shift = 0.0
            with (
                patch.dict(ev.CARDS, cards, clear=True),
                patch.object(
                    ev,
                    "load_suite",
                    side_effect=lambda t, c, include_test: _data(include_test, time=t == "traffic", shift=shift),
                ) as load,
            ):
                receipt = ev.validate(path, bank, path)
                self.assertEqual([call.kwargs for call in load.call_args_list], [{"include_test": False}] * 10)
                self.assertLess((path / "selection.json").stat().st_size, 10_000_000)
                report = ev.score_test(path, path / "selection.json", path / "out")
                self.assertEqual(report["summary"]["qwen"]["tasks"], 10)
                self.assertTrue(report["tasks"]["auto"]["gates"]["qwen"]["viable"])
                time = report["tasks"]["traffic"]
                self.assertEqual(time["methods"]["classical_champion"]["candidate"], "naive_x")
                self.assertFalse(time["methods"]["qwen_policy"]["has_active_proposed_formula"])
                self.assertEqual(time["comparisons"][ev.PRIMARY]["familywise_lower"], 0)
                archived = json.loads((path / "out/scorecard.json").read_text())["tasks"]
                for task, stats in report["tasks"].items():
                    panel = pd.read_csv(path / "out" / stats["predictions_file"])
                    candidates = receipt["payload"]["tasks"][task]["candidates"]
                    for method in archived[task]["methods"].values():
                        c = candidates[method["candidate"]]
                        admitted = [
                            f["formula"] for f in c.get("formula_checks", []) if f["compiled"] and f["reason"] is None
                        ]
                        weights = method["formula_coefficients"]
                        self.assertEqual(list(weights), admitted if c["kind"] == "lasso" else [])
                        self.assertEqual(
                            method["active_formulas"], [f for f, beta in weights.items() if abs(beta) > 1e-8]
                        )
                        self.assertEqual(
                            method["has_active_proposed_formula"], bool(c.get("arm") and method["active_formulas"])
                        )
                    truth = _data(True, time=task == "traffic")
                    np.testing.assert_array_equal(panel.row_id, truth.features.index[truth.split == "test"])
                    both = panel[["qwen_policy", "classical_champion"]].sub(panel.target, axis=0).pow(2).mean()
                    self.assertAlmostEqual(stats["comparisons"][ev.PRIMARY]["gain"], 1 - both.iloc[0] / both.iloc[1])
                shift = 1000.0
                with threadpool_limits(limits=1):
                    ev._score_task("auto", _data(True, shift=shift), receipt["payload"]["tasks"]["auto"], path)
                a = pd.read_csv(path / "out/auto-predictions.csv.gz")
                b = pd.read_csv(path / "auto-predictions.csv.gz")
                np.testing.assert_array_equal(a.drop(columns="target"), b.drop(columns="target"))
                np.testing.assert_allclose(a.target + 1000, b.target)
                receipt["payload"]["tasks"]["auto"]["n_train"] += 1
                (path / "bad.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "receipt"):
                    ev.score_test(path, path / "bad.json", path)


if __name__ == "__main__":
    main()
