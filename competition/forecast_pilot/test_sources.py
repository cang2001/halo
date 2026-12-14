import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from competition.forecast_pilot import sources


class TestForecastSources(unittest.TestCase):
    def test_french_value_weighted_units_and_missing(self):
        names = ["Agric", "Oil", *[f"sector{i}" for i in range(47)]]
        row = ["1.25", "-99.99", "-999", *(["-0.02"] * 46)]
        raw = "\n".join(
            [
                "Notes",
                " Average Value Weighted Returns -- Daily",
                "," + ",".join(names),
                "20260105," + ",".join(row),
                "",
                " Average Equal Weighted Returns -- Daily",
                "," + ",".join(names),
                "20260105," + ",".join(["88"] * 49),
            ]
        )
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("49_Industry_Portfolios_Daily.csv", raw)
        with patch.object(sources, "_snapshot", return_value=buf.getvalue()):
            actual = sources.load_returns(Path("unused"))
        self.assertEqual(list(actual.index), [pd.Timestamp("2026-01-05")])
        self.assertEqual(actual.shape, (1, 49))
        self.assertEqual(actual.iat[0, 0], 0.0125)
        self.assertTrue(actual.iloc[0, 1:3].isna().all())
        self.assertEqual(actual.iat[0, 3], -0.0002)

    def test_catalog_discovers_link_text_and_legacy_csv(self):
        markup = b"""
            <a href="https://cdn-api.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv">
                Cboe Crude Oil ETF Volatility Index (OVX<sup>SM</sup>)</a>
            <a href="https://cdn-api.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv">repeat</a>
            <a href="https://cdn.cboe.com/resources/us/indices/vxocurrent.csv">Old VXO index history</a>
            <a href="https://example.org/FAKE_History.csv">Other</a>
            <a href="https://cdn.cboe.com/index.xls">Historical spreadsheet</a>
        """
        with patch.object(sources, "_snapshot", return_value=markup):
            result = sources.load_catalog(Path("unused"))
        self.assertEqual([row["symbol"] for row in result], ["OVX", "VXO"])
        self.assertEqual(result[0]["title"], "Cboe Crude Oil ETF Volatility Index (OVX)")
        self.assertEqual(result[1]["url"], "https://cdn.cboe.com/resources/us/indices/vxocurrent.csv")

    def test_history_uses_only_previous_observations_and_expires(self):
        dates = pd.to_datetime(["2004-01-01", "2004-01-02", "2004-01-05", "2004-01-06", "2004-01-12", "2004-01-13"])
        record = {"symbol": "VXO", "url": "https://cdn.cboe.com/resources/us/indices/vxocurrent.csv"}
        base = "Information,,,,\nDate   ,Open,High ,Low ,Close\n1/2/2004,2,4,1,3\n1/5/2004,1,6,1,5\n"
        with patch.object(sources, "_snapshot", return_value=base.encode()):
            actual = sources.load_external(record, Path("unused"), dates)
        np.testing.assert_allclose(actual, [np.nan, np.nan, 3, 5, 5, np.nan], equal_nan=True)
        with patch.object(sources, "_snapshot", return_value=(base + "1/13/2004,8,8,8,8\n").encode()):
            extended = sources.load_external(record, Path("unused"), dates)
        pd.testing.assert_series_equal(actual, extended)

    def test_ambiguous_catalog_symbols(self):
        markup = b"""
            <a href="https://cdn.cboe.com/resources/VXO_History.csv">New VXO</a>
            <a href="https://cdn.cboe.com/resources/vxocurrent.csv">Legacy VXO</a>
        """
        with (
            patch.object(sources, "_snapshot", return_value=markup),
            self.assertRaisesRegex(ValueError, "same symbol"),
        ):
            sources.load_catalog(Path("unused"))

    def test_symbol_column_and_off_calendar_observation(self):
        dates = pd.to_datetime(["2026-01-06", "2026-01-08"])
        data = b"DATE,OVX\n2026-01-05,4.1\n2026-01-06,7.5\n2026-01-07,8.3\n"
        record = {
            "symbol": "OVX",
            "url": "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv",
        }
        with patch.object(sources, "_snapshot", return_value=data):
            got = sources.load_external(record, Path("unused"), dates)
        np.testing.assert_allclose(got, [4.1, 8.3])

    def test_snapshot_replay_and_hash_check(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            url = sources.CBOE_CATALOG_URL
            with patch.object(sources, "urlopen", return_value=BytesIO(b"snapshot")) as request:
                self.assertEqual(sources._snapshot(url, cache), b"snapshot")
                self.assertEqual(sources._snapshot(url, cache), b"snapshot")
                request.assert_called_once()
            metadata = next((cache / "sources").glob("*.json"))
            digest = json.loads(metadata.read_bytes())["sha256"]
            (cache / "sources" / digest).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sources._snapshot(url, cache)

    def test_formula_causal_windows_and_prefix_invariance(self):
        index = pd.date_range("2026-01-01", periods=8)
        r = pd.Series([1, -2, 3, -4, 5, -6, 7, -8], index=index, dtype=float)
        market = r / 2
        expr = "mean(lag(r, 1), 2) * abs(market) + std(r, 2)"
        actual = sources.formula(expr, {"r": r, "market": market})
        np.testing.assert_allclose(actual.iloc[:4], [np.nan, np.nan, 1.75, 4.5], equal_nan=True)
        prefix = sources.formula(expr, {"r": r.iloc[:5], "market": market.iloc[:5]})
        pd.testing.assert_series_equal(actual.iloc[:5], prefix)
        np.testing.assert_allclose(sources.formula("logabs(r)", {"r": r}), np.log(abs(r) + 1e-12))
        np.testing.assert_allclose(sources.formula("zscore(r, 2)", {"r": r})[1:], [-1, 1, -1, 1, -1, 1, -1])

    def test_invalid_formulas(self):
        r = pd.Series([1, 2], index=pd.date_range("2026-01-01", periods=2))
        for expr in [
            "r.shift(-1)",
            "r[-1]",
            "lag(r,-1)",
            "mean(r,121)",
            "mean(r,2.0)",
            "sum(r)",
            "ext",
            "2*3",
            "r**2",
            "abs(r, 1)",
            "lag(r, n=1)",
            "1e101*r",
            "1e999*r",
            "r/0",
            "r" + "+r" * 100,
        ]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                sources.formula(expr, {"r": r})
        with self.assertRaisesRegex(ValueError, "ordered"):
            sources.formula("mean(r, 2)", {"r": r.iloc[::-1]})
        with self.assertRaisesRegex(ValueError, "share"):
            sources.formula("r+market", {"r": r, "market": r.iloc[:1]})
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            sources.formula("r", {"r": r.replace(2, np.inf)})

    def test_division_by_time_varying_zero_is_missing_on_that_date(self):
        index = pd.date_range("2026-01-01", periods=4)
        series = {"r": pd.Series([1, 2, 3, 4], index=index), "market": pd.Series([1, 0, 6, 2], index=index)}
        result = sources.formula("r / market", series)
        np.testing.assert_allclose(result, [1, np.nan, 0.5, 2], equal_nan=True)
        with self.assertRaisesRegex(ValueError, "scalar zero"):
            sources.formula("r / (2 - 2)", series)
