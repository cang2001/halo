"""Check hourly basis timing, relative-alpha selection and frozen predictions on synthetic auctions."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

from competition.forecast_pilot import belgian_lasso as be


def synthetic():
    index = pd.date_range(be.HISTORY_START, be.TEST_STOP, freq="h", inclusive="left")
    rng = np.random.default_rng(225)
    fr, load, gen, wind = rng.normal(size=(4, len(index)))
    spike = load * gen
    y = 10 + load + spike + rng.normal(0, 0.2, len(index))
    panel = pd.DataFrame(dict(zip(be.SOURCES, (y, fr, load, gen, wind), strict=True)), index=index)
    features = {"control": pd.DataFrame(index=index)}
    for i, name in enumerate(be.AUGMENTED):
        signal = spike if name == "price_spikes" else rng.normal(size=len(index))
        features[name] = pd.DataFrame(
            {f"signal_{i}": signal, f"square_{i}": wind**2, f"missing_{i}": np.nan}, index=index
        )
    return panel, features


class BelgianLassoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.features = synthetic()
        cls.design, no_predictions = be.fit_banks(cls.panel, cls.features)
        assert no_predictions is None

    def test_clock_and_daily_lags(self):
        data = be._data(self.panel, self.features, be.TEST_START)
        date = pd.Timestamp("2013-03-31")
        i = data.dates.get_loc(date)
        compact, wide = data.bases["compact"], data.bases["wide"]
        self.assertEqual((len(compact.names), len(wide.names)), (24, 415))
        slot = date + pd.Timedelta(hours=9)
        self.assertEqual(
            compact.hour(9)[i, compact.names.index("be_price_d1")], self.panel.be_price[slot - pd.Timedelta(days=1)]
        )
        self.assertEqual(
            compact.hour(9)[i, compact.names.index("be_previous_max")], self.panel.loc["2013-03-30", "be_price"].max()
        )
        self.assertEqual(
            wide.hour(9)[i, wide.names.index("fr_price_d3_h19")],
            self.panel.fr_price[date - pd.Timedelta(days=3) + pd.Timedelta(hours=19)],
        )
        self.assertEqual(
            wide.hour(9)[i, wide.names.index("fr_load_d0_h23")], self.panel.fr_load[date + pd.Timedelta(hours=23)]
        )
        changed = self.panel.copy()
        changed.loc[str(date.date()), list(be.PRICES)] += 1e6
        alt = be._data(changed, self.features, be.TEST_START)
        for basis in data.bases:
            np.testing.assert_array_equal(data.bases[basis].values[i], alt.bases[basis].values[i])
            self.assertFalse(np.array_equal(data.bases[basis].values[i + 1], alt.bases[basis].values[i + 1]))

    def test_folds_and_pooled_selections(self):
        d = self.design
        bounds = [(x["train_last"], x["validation_start"], x["validation_last"]) for x in d["folds"]]
        self.assertEqual(
            bounds,
            [
                ("2012-12-31", "2013-01-01", "2013-03-31"),
                ("2013-03-31", "2013-04-01", "2013-06-30"),
                ("2013-06-30", "2013-07-01", "2013-09-30"),
                ("2013-09-30", "2013-10-01", "2013-12-31"),
            ],
        )
        self.assertEqual(d["refit"]["last"], "2013-12-31")
        hours = [r["validation_hours"] for r in d["folds"]]
        self.assertEqual(sum(hours), 8760)
        for entry in [*d["baselines"].values(), *d["banks"].values()]:
            pooled = np.average(entry["oof_mse_by_quarter"], axis=0, weights=hours)
            np.testing.assert_allclose(entry["oof_mse"], pooled, rtol=1e-13)
            self.assertEqual(entry["alpha_ratio"], be.ALPHA_RATIOS[be._pick(pooled)])
        self.assertEqual(d["winning_bank"], "price_spikes")
        self.assertEqual(be._pick([1.0 + 2e-11, 1.0]), 0)
        self.assertEqual(be._pick([1.01, 1.0]), 1)
        self.assertEqual(len(d["models"]), 8)

    def test_standardization_path_matches_independent_lasso(self):
        rng = np.random.default_rng(523)
        x = rng.normal(size=(230, 5))
        x[::12, 0] = np.nan
        x[:, 4] = np.nan
        y = rng.normal(size=200) + np.nan_to_num(x[:200, 0])
        fit = be._scale(x, 200)
        with np.errstate(invalid="raise"):
            weights, center, scale, maximum = be._path(fit, y, [0.3])
        z = (y - y.mean()) / y.std()
        self.assertAlmostEqual(maximum, np.max(np.abs(fit.train.T @ z)) / len(y))
        ref = Lasso(alpha=0.3 * maximum, fit_intercept=False, tol=1e-10).fit(fit.train, z)
        np.testing.assert_allclose(
            (fit.valid @ weights[:, 0]) * scale + center, ref.predict(fit.valid) * y.std() + y.mean(), atol=2e-6
        )
        outlier = x.copy()
        outlier[200:] = 1e12
        refit = be._scale(outlier, 200)
        np.testing.assert_array_equal(fit.train, refit.train)
        self.assertEqual((fit.median[4], fit.center[4], fit.scale[4]), (0, 0, 1))

    def test_certificate_on_collinear_columns_and_degenerate_lars_path(self):
        rng = np.random.default_rng(72)
        raw = rng.normal(size=(170, 4))
        raw[:, 3] = raw[:, 0] + 1e-8 * raw[:, 3]
        y = raw[:, 0] + 0.2 * raw[:, 1] + rng.normal(0, 0.4, len(raw))
        x = be._scale(raw, len(y))
        standardized = np.asarray((y - y.mean()) / y.std())
        xy = x.train.T @ standardized
        grid = (np.abs(xy).max() / len(y)) * np.array([0.3, 0.06, 0.001])
        path = be._certified_path(x, standardized, xy, grid)
        self.assertLess(be._dual_gaps(x.train, standardized, path, grid).max(), 1e-6)
        bad = (np.array([grid[0], grid[0]]), [], np.zeros((raw.shape[1], 2)))
        with patch.object(be, "lars_path_gram", return_value=bad):
            recovered = be._certified_path(x, standardized, xy, grid)
        self.assertLess(be._dual_gaps(x.train, standardized, recovered, grid).max(), 1e-6)
        np.testing.assert_allclose(x.train @ path, x.train @ recovered, atol=2e-5)

    def test_certificate_escalates_when_the_first_correction_stops_early(self):
        rng = np.random.default_rng(72)
        raw = rng.normal(size=(170, 4))
        y = raw[:, 0] + 0.2 * raw[:, 1] + rng.normal(0, 0.4, len(raw))
        x = be._scale(raw, len(y))
        standardized = np.asarray((y - y.mean()) / y.std())
        xy = x.train.T @ standardized
        grid = (np.abs(xy).max() / len(y)) * np.array([0.3, 0.06, 0.001])
        bad = (np.array([grid[0], grid[0]]), [], np.zeros((raw.shape[1], 2)))
        real = be.lasso_path
        calls = []

        def early_first(*args, **kwargs):
            # The first correction returns its zero warm start, as a solver stopping at once would.
            calls.append(kwargs["tol"])
            if len(calls) == 1:
                return None, kwargs["coef_init"][:, None].copy(), None
            return real(*args, **kwargs)

        with patch.object(be, "lars_path_gram", return_value=bad), patch.object(be, "lasso_path", early_first):
            recovered = be._certified_path(x, standardized, xy, grid)
        self.assertLess(be._dual_gaps(x.train, standardized, recovered, grid).max(), 1e-6)
        self.assertEqual(calls[:2], [1e-6, 1e-12])

    def test_frozen_replay_weekly_and_future_changes(self):
        lock = json.loads(json.dumps(self.design))
        with patch.object(be, "_path", side_effect=AssertionError("score performed a refit")):
            _, scored = be.fit_banks(self.panel, self.features, score=True, locked=lock)
        self.assertEqual(scored.shape, (8760, 11))
        self.assertEqual(scored.index[0], be.TEST_START)
        self.assertEqual(scored.index[-1], be.TEST_STOP - pd.Timedelta(hours=1))
        np.testing.assert_array_equal(scored.control, scored[lock["winning_basis"] + "_control"])
        np.testing.assert_array_equal(scored.weekly_naive, self.panel.be_price.shift(168).loc["2014"])
        self.assertTrue(np.isfinite(scored.to_numpy()).all())
        changed = self.panel.copy()
        changed.loc["2014-06-01":, list(be.PRICES)] += 10
        _, perturbed = be.fit_banks(changed, self.features, score=True, locked=lock)
        np.testing.assert_array_equal(
            scored.drop(columns="actual").loc[:"2014-06-01"], perturbed.drop(columns="actual").loc[:"2014-06-01"]
        )
        earlier = be._data(self.panel, self.features, be.TEST_START)
        later = be._data(changed, self.features, be.TEST_STOP)
        self.assertEqual(earlier.training_sha256, later.training_sha256)
        self.assertGreater(lock["banks"]["price_spikes"]["activity"]["hours_with_active_added_feature"], 0)

    def test_locked_and_date_failures(self):
        with self.assertRaisesRegex(ValueError, "saved"):
            be.fit_banks(self.panel, self.features, score=True)
        modified = copy.deepcopy(self.design)
        modified["winning_bank"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unchanged"):
            be.fit_banks(self.panel, self.features, score=True, locked=modified)
        changed = self.panel.copy()
        changed.loc["2013-01-02", "fr_load"] += 1
        with self.assertRaisesRegex(ValueError, "Training inputs"):
            be.fit_banks(changed, self.features, score=True, locked=self.design)
        missing = self.panel.drop(pd.Timestamp("2014-01-01 09:00"))
        with self.assertRaisesRegex(ValueError, "every required"):
            be.fit_banks(missing, self.features, score=True, locked=self.design)
        wrong = dict(self.features)
        wrong["classical"] = wrong["classical"].iloc[1:]
        with self.assertRaisesRegex(ValueError, "match the full"):
            be.fit_banks(self.panel, wrong)
