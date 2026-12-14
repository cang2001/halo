"""Check time alignment, sparse validation and paired scoring on synthetic hourly auctions."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot import german_evaluation as ge


def synthetic_panel():
    index = pd.date_range(ge.FIRST_DAY, "2017-12-31 23:00", freq="h")
    rng = np.random.default_rng(7)
    r = rng.uniform(4, 12, len(index))
    market = rng.uniform(1, 4, len(index))
    ext = pd.Series(rng.normal(size=len(index)), index=index)
    lear = rng.normal(30, 3, len(index))
    price = lear + (r - 8) * ext + rng.normal(0, 0.2, len(index))
    return pd.DataFrame({"price": price, "lear": lear, "r": r, "market": market}, index=index), ext


class GermanEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.ext = synthetic_panel()

    def test_2016_prompt_insensitive_to_every_2017_input_and_target(self):
        before = ge.training_diagnostics(self.panel, self.ext)
        changed = self.panel.copy()
        changed.loc["2017", :] = -1e8
        ext = self.ext.copy()
        ext.loc["2017"] = np.nan
        self.assertEqual(before, ge.training_diagnostics(changed, ext))
        self.assertEqual((before["fit_hours"], before["validation_hours"]), (6552, 2160))

    def test_ordered_benchmark_slots_across_dst_and_source_alignment(self):
        raw = ge._inputs(self.panel, self.ext)
        enriched = ge._enriched(raw)
        for t in ("2017-03-26 02:00", "2017-10-29 02:00"):
            t = pd.Timestamp(t)
            self.assertEqual(enriched["r_lag_24"][t], self.panel.r[t - pd.Timedelta(days=1)])
            self.assertEqual(
                enriched["market_ramp_1"][t], self.panel.market[t] - self.panel.market[t - pd.Timedelta(hours=1)]
            )
        with self.assertRaisesRegex(ValueError, "align"):
            ge._inputs(self.panel, self.ext.iloc[1:])
        with self.assertRaisesRegex(ValueError, "every published"):
            ge._validate_panel(self.panel.drop(pd.Timestamp("2017-03-26 02:00")), ge.FOLDS[-1][1])

    def test_archive_loader_rejects_distinct_actuals(self):
        day = self.panel.iloc[:24].copy()
        published = day.rename(columns={"price": "Real price", "lear": "LEAR Ensemble"})
        raw = day[["price", "r", "market"]].set_axis(["Price", "Ampirion Load Forecast", "PV+Wind Forecast"], axis=1)
        with tempfile.TemporaryDirectory() as directory:
            forecast, inputs = Path(directory, "archive.csv"), Path(directory, "inputs.csv")
            published[["Real price", "LEAR Ensemble"]].to_csv(forecast)
            raw.to_csv(inputs)
            loaded = ge.load_german_panel(forecast, inputs, end=ge.FIRST_DAY)
            np.testing.assert_allclose(loaded[day.columns], day)
            raw.iloc[2, 0] += 12
            raw.to_csv(inputs)
            with self.assertRaisesRegex(ValueError, "disagree"):
                ge.load_german_panel(forecast, inputs, end=ge.FIRST_DAY)

    def test_constant_and_unobserved_design_columns_ignore_later_values(self):
        x = np.array([[1.1, np.nan], [1.1, np.nan], [2.3, 5.1]])
        rows = np.array([True, True, False])
        transformed, target, _, _ = ge._standardize(x, rows, np.asarray([2.2, 2.2, 30.0]))
        np.testing.assert_array_equal(transformed[rows], np.zeros((2, 2)))
        np.testing.assert_array_equal(target, [0, 0])
        self.assertTrue(np.isfinite(transformed).all())

    def test_roll_forward_support_uses_only_earlier_labels(self):
        raw = {"r": self.panel.r, "market": self.panel.market, "addition": self.panel.r * self.ext}
        original = ge._fit_corrections(self.panel, raw)
        changed = self.panel.copy()
        changed.loc[ge.FOLDS[1][0] :, "price"] += 30
        later = ge._fit_corrections(changed, raw)
        for mode in ge.MODES:
            self.assertEqual(original[mode].validation_mse, later[mode].validation_mse)
            self.assertEqual(original[mode].fits, later[mode].fits)
            left, right = original[mode].errors, later[mode].errors
            pd.testing.assert_series_equal(left.loc[: ge.FOLDS[0][1]], right.loc[: ge.FOLDS[0][1]])
            if len(left.loc[ge.FOLDS[1][0] :]):
                np.testing.assert_allclose(right.loc[ge.FOLDS[1][0] :] - left.loc[ge.FOLDS[1][0] :], 30)
        for fit in original["cap2"].fits:
            self.assertLessEqual(max(fit["refit_active"], fit["calibration_active"]), 2)
        for fit in original["exact2"].fits:
            if fit:
                self.assertEqual((fit["refit_active"], fit["calibration_active"]), (2, 2))
        self.assertEqual(original["cap2"].fits[0]["last_refit_day"], ge.DESIGN_END)
        self.assertEqual(original["cap2"].fits[1]["last_refit_day"], ge.FOLDS[0][1])
        self.assertEqual([fit["refit_hours"] for fit in original["cap2"].fits], [8712, 13080])
        changed = self.panel.copy()
        changed.loc[ge.FOLDS[0][0] : ge.FOLDS[0][1], "price"] += 20
        earlier = ge._fit_corrections(changed, raw)
        self.assertEqual(original["cap2"].fits[0], earlier["cap2"].fits[0])
        self.assertEqual(original["cap2"].validation_mse, earlier["cap2"].validation_mse)
        self.assertFalse(
            np.allclose(original["cap2"].errors.loc[ge.FOLDS[1][0] :], earlier["cap2"].errors.loc[ge.FOLDS[1][0] :])
        )

    def test_source_cancellation_affine_span_and_fixed_ticket_selection(self):
        inputs = ge._inputs(self.panel, self.ext)
        basis = ge._enriched(inputs)
        audit = ge._feature("(r+ext)-ext", inputs, basis)
        self.assertTrue(audit["uses_external_input"])
        self.assertFalse(audit["changes_when_design_external_permuted"])
        self.assertIn("r", audit["near_existing"])
        self.assertFalse(audit["outside_design_linear_span"])
        spread = ge._feature("r-market", inputs, basis)
        self.assertFalse(spread["outside_design_linear_span"])
        self.assertEqual(spread["near_existing"], [])
        with self.assertRaisesRegex(ValueError, "varying"):
            ge._feature("ext-ext", inputs, basis)
        a, b = ge._Result(1, [], pd.Series([999])), ge._Result(1, [], pd.Series([0]))
        methods = {"baseline": {"cap2": a}, "candidate": {"cap2": b}}
        self.assertEqual(ge._select(methods, ["baseline", "candidate"], "cap2"), "baseline")
        b.validation_mse -= 5e-13
        self.assertEqual(ge._select(methods, ["baseline", "candidate"], "cap2"), "baseline")

    def test_assigned_scores_gate_daily_replay_and_missing(self):
        proposals = {"term": '["mul","r","ext"]', "malformed": "[", "absent": None}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "daily.csv")
            result = ge.evaluate_german(
                self.panel,
                proposals,
                {"term": self.ext, "malformed": None, "absent": self.ext},
                draws=8,
                daily_path=path,
            )
            daily = pd.read_csv(path)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["counts"], {"assigned": 3, "valid": 1, "invalid": 1, "missing": 1})
        tickets = result["tickets"]
        self.assertTrue(tickets["term"]["qwen"]["near_matched_classical"])
        self.assertEqual(tickets["malformed"]["classical"]["formula"], ge.RAW_FORMULAS[1])
        self.assertEqual(tickets["absent"]["classical"]["formula"], ge.EXTERNAL_FORMULAS[2])
        self.assertIsNone(tickets["absent"]["cap2"]["assigned_qwen_method"])
        self.assertEqual(
            tickets["malformed"]["cap2"]["assigned_qwen_method"], tickets["malformed"]["cap2"]["best_control"]
        )
        bank = result["banks"]["cap2"]
        self.assertEqual(bank["selected_qwen_ticket"], "term")
        self.assertTrue(all(bank["selected_addition_active_by_fold"]))
        self.assertTrue(bank["selected_addition_outside_rich_span_and_not_near_existing"])
        self.assertEqual(bank["selected_same_source_control"], tickets["term"]["cap2"]["best_control"])
        self.assertTrue(bank["gate"]["both_folds_mse_gain_at_least_3pct"])
        self.assertFalse(bank["gate"]["all_conditions_hold"])
        comparison = result["comparisons"][bank["qwen_vs_same_source_control"]]
        self.assertEqual([fold["hours"] for fold in comparison["folds"]], [4368, 4368])
        self.assertEqual(comparison["pooled"]["hours"], 8736)
        means = daily.loc[daily["mode"] == "cap2"].groupby("method")[["mse", "mae"]].mean()
        pred, ref = bank["selected"]["qwen"], bank["selected_same_source_control"]
        for metric in ("mse", "mae"):
            self.assertAlmostEqual(
                comparison["pooled"][metric]["gain"], 1 - means.at[pred, metric] / means.at[ref, metric]
            )
        match = result["comparisons"][bank["qwen_vs_classical"]]
        self.assertEqual(match["pooled"]["mse"]["gain"], 0.0)

    def test_unattainable_exact_two_and_perfect_comparator(self):
        panel = self.panel.assign(price=self.panel.lear)
        result = ge._fit_corrections(panel, {"r": panel.r})
        self.assertIsNone(result["exact2"].validation_mse)
        self.assertEqual(result["exact2"].fits, [None, None])
        self.assertIsNone(result["exact2"].summary()["pooled"])
        self.assertEqual(result["cap2"].summary()["pooled"]["mse"], 0)
        equal = ge._comparison(result["cap2"], ge._unadjusted(panel), draws=4)
        self.assertIsNone(equal["pooled"]["mse"]["gain"])
        self.assertEqual(equal["pooled"]["mse"]["undefined_draws"], 4)


if __name__ == "__main__":
    unittest.main()
