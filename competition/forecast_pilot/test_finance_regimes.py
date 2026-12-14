"""Check purged regime and forward splits, candidate selection with a planted VIX law, refits and proposal banks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import finance_regimes as study


def _synthetic(seed=3):
    """Return industry returns whose volatility follows a latent level that VIX reports one day late."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("1990-01-02", "2026-09-30")
    latent = np.zeros(len(index))
    for t in range(1, len(index)):
        latent[t] = 0.98 * latent[t - 1] + 0.14 * rng.normal()
    sigma = 0.01 * np.exp(latent)
    panel = pd.DataFrame({name: sigma * rng.normal(size=len(index)) for name in ("Aero", "Other")}, index=index)
    vix = pd.Series(100 * np.sqrt(252) * sigma, index=index).shift(1)
    return panel, vix


class FinanceRegimeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.vix = _synthetic()
        cls.data = study.industry_data(cls.panel, cls.vix, "Aero")

    def test_splits_never_share_a_label_session_across_partitions(self):
        index = self.data.columns.index
        for kind in study.SPLITS:
            split = study.assign_split(index, self.data.eligible, self.vix, kind)
            positions = {p: np.flatnonzero(split == p) for p in ("train", "valid", "test")}
            for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
                gap = np.abs(positions[a][:, None] - positions[b][None, :]).min()
                self.assertGreater(gap, study.HORIZON, (kind, a, b))
            self.assertTrue((index[positions["train"]] >= study.FIT_START).all())
            label_end = index.to_series().shift(-study.HORIZON)
            develop = np.concatenate([positions["train"], positions["valid"]])
            self.assertTrue((label_end.iloc[develop] < study.HOLDOUT).all())
        forward = study.assign_split(index, self.data.eligible, self.vix, "forward")
        self.assertTrue((index[forward == "test"] >= study.HOLDOUT).all())
        self.assertTrue((label_end[forward == "train"] < study.VALID_START).all())
        regime = study.assign_split(index, self.data.eligible, self.vix, "regime")
        means = {p: self.vix[regime == p].mean() for p in ("train", "valid", "test")}
        self.assertLess(means["train"], means["valid"])
        self.assertLess(means["valid"], means["test"])
        months = {p: set(index[regime == p].to_period("M")) for p in ("train", "valid", "test")}
        self.assertFalse(months["train"] & months["test"])

    def test_selection_keeps_a_planted_vix_law_and_refits_it(self):
        good = ["logabs(ext)"]
        noise = ["lag(r, 10)"]
        bank = {"codex": [good], "qwen": [noise], "frontier": [noise, []]}
        split = study.assign_split(self.data.columns.index, self.data.eligible, self.vix, "forward")
        grids = {"boost": [{"max_leaf_nodes": 7, "learning_rate": 0.1}]}
        with (
            threadpool_limits(limits=1),
            patch.object(study, "NONLINEAR", ("boost",)),
            patch.dict(study.GRIDS, grids, clear=False),
            patch.object(study, "CLASSICAL", {k: study.CLASSICAL[k] for k in ("har", "har_vix_market")}),
        ):
            lock = study.select_industry(self.data, split, bank)
            plan = lock["candidates"]["codex_1_raw"]
            self.assertEqual(plan["validation_active_formulas"], ["codex/logabs(ext)"])
            har = lock["candidates"]["har"]["validation_mse"]
            self.assertLess(plan["validation_mse"], 0.95 * har)
            self.assertLess(lock["candidates"][lock["methods"]["codex_plan"]]["validation_mse"], 0.95 * har)
            self.assertEqual(lock["candidates"]["frontier_2_raw"]["formulas"], [])
            self.assertEqual(
                lock["pretest_sha256"], study._pretest_digest(self.data, study._development_rows(split)[0])
            )
            prediction, active = study._predict("codex_1_raw", lock, self.data, split)
            self.assertEqual(len(prediction), int((split == "test").sum()))
            self.assertEqual(active, ["codex/logabs(ext)"])
            target = self.data.target.to_numpy()[split == "test"]
            har_prediction, har_active = study._predict("har", lock, self.data, split)
            self.assertEqual(har_active, [])
            self.assertLess(np.square(prediction - target).mean(), np.square(har_prediction - target).mean())

    def test_a_reply_outside_the_grammar_is_an_empty_set(self):
        self.assertEqual(study._parsed("not json"), [])
        self.assertEqual(study._parsed(None), [])
        self.assertEqual(len(study._parsed('["logabs","ext"]')), 1)
        columns, rejected = study._formula_columns("qwen", ["logabs(ext)", "lag(r, 500)"], self.data)
        self.assertEqual(list(columns), ["qwen/logabs(ext)"])
        self.assertEqual(rejected, ["lag(r, 500)"])

    def test_banks_hold_the_frozen_codex_and_qwen_sets(self):
        rows = [
            {"industry": i, "sample": s, "result": '["logabs","ext"]' if s == 1 else "nonsense"}
            for i in study.INDUSTRIES
            for s in study.FRONTIER_SAMPLES
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(
                json.dumps({"model": study.FRONTIER_MODEL, "experiment": study.FRONTIER_EXPERIMENT, "rows": rows})
            )
            banks = study.proposal_banks(path)
        self.assertEqual(set(banks), set(study.INDUSTRIES))
        self.assertEqual(len(banks["Aero"]["codex"][0]), 3)
        self.assertEqual(banks["Aero"]["frontier"][1], [])
        self.assertEqual(len(banks["Steel"]["qwen"][0]), 1)
        self.assertIn("mean", banks["Steel"]["qwen"][0][0])


if __name__ == "__main__":
    main()
