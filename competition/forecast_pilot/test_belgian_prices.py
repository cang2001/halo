"""Check forecast-origin feature availability and the two distinct feasibility thresholds."""

import json
import unittest

import numpy as np
import pandas as pd

from competition.forecast_pilot.belgian_prices import RECORDS, build_features, summarize


class TestBelgianFeatures(unittest.TestCase):
    def test_current_auction_prices_are_unavailable(self):
        index = pd.date_range("2012-01-09", periods=24 * 8, freq="h")
        x = np.arange(len(index), dtype=float)
        panel = pd.DataFrame(
            {"be_price": x, "fr_price": x / 3, "fr_load": 400 + x, "fr_generation": 450 + x, "de_renewables": 50 + x},
            index=index,
        )
        definitions = json.loads((RECORDS / "features.json").read_bytes())
        before = build_features(panel, definitions)
        day = index[-24].normalize()
        panel.loc[day:, ["be_price", "fr_price"]] += 100_000
        after = build_features(panel, definitions)
        for bank in before:
            pd.testing.assert_frame_equal(before[bank], after[bank])
        spread = before["price_coupling"]["absolute_previous_spread"].iloc[-1]
        self.assertAlmostEqual(spread, abs(x[-25] - x[-25] / 3))

    def test_majority_and_halving_use_different_thresholds(self):
        index = pd.date_range("2014-01-01", "2014-12-31 23:00", freq="h")
        predictions = pd.DataFrame(
            {"actual": 0.0, "control": 2.0, "a": 1.0, "b": 1.6, "c": 1.9, "d": 2.0, "e": 3.0}, index=index
        )
        score, daily = summarize(predictions, list("abcde"), "e")
        self.assertEqual(score["point_wins"], list("abc"))
        self.assertTrue(score["majority_improved"])
        self.assertEqual(score["at_least_50_percent_reduction"], ["a"])
        self.assertEqual(score["best_observed_on_test"], "a")
        self.assertFalse(score["selected_positive_both_halves_and_interval"])
        self.assertEqual(len(daily), 365)
