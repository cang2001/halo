"""Check exact-hour lags, test sealing, and grouping by repeated physical settings."""

import hashlib
import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from competition.forecast_pilot import domain_data as domain


def _bike_rows():
    clock = pd.date_range("2012-03-23", "2012-04-03", freq="h").union(
        pd.date_range("2012-07-22", "2012-08-02", freq="h")
    )
    rows = []
    for stamp in clock:
        if stamp == pd.Timestamp("2012-07-31 01:00"):
            continue
        hour = int((stamp - pd.Timestamp("2011-01-01")) / pd.Timedelta(hours=1))
        rows.append(
            [
                hour,
                stamp.strftime("%Y-%m-%d"),
                1,
                1,
                stamp.month,
                stamp.hour,
                0,
                (stamp.dayofweek + 1) % 7,
                int(stamp.dayofweek < 5),
                1,
                hour / 10000,
                0,
                hour / 20000,
                hour / 30000,
                "unused",
                "unused",
                hour,
            ]
        )
    return rows


def _physical_rows(task):
    rows, expected = [], []
    for i in range(11):
        if task == "concrete":
            design = [str(i), "0", "50", "160", "1.5", "900", "750"]
            doses = [*design, "7"], [str(i) + ".00", "-0.0", "5e1", "160.00", "1.500", "900", "0750.0", "28"]
        else:
            design = [str(i), "0.3", "50", "0.0125"]
            doses = ["500", *design], ["1000", str(i) + ".0", "0.3000", "5e1", "1.25e-2"]
        group = hashlib.sha256("|".join(design).encode("ascii")).hexdigest()
        for j, dose in enumerate(doses):
            rows.append([*dose, str(10 * i + j)])
            expected.append(group)
    # Exact duplicate input with an independent response must remain in the same split.
    rows.append([*rows[0][:-1], "123"])
    expected.append(expected[0])
    return rows, expected


def _seoul_fixture():
    clock = pd.date_range("2018-06-20", "2018-07-02", freq="h").union(
        pd.date_range("2018-08-18", "2018-09-02", freq="h")
    )
    rows = {}
    for stamp in clock:
        if stamp == pd.Timestamp("2018-08-28 03:00"):
            continue
        t = (stamp - pd.Timestamp("2017-12-01")) // pd.Timedelta(hours=1)
        h = stamp.hour
        operating = stamp != pd.Timestamp("2018-08-29 12:00")
        rows[stamp] = [
            f"{stamp.day}/{stamp.month}/{stamp.year}",
            t if operating else 0,
            h,
            -7 + t / 10000,
            47 + t / 20000,
            2 + t / 30000,
            1200 + h,
            -2.5 + h / 100,
            0.1 + h / 100,
            3 + h / 20,
            0.5 + h / 100,
            "Summer",
            "Holiday" if stamp.date() == date(2018, 8, 27) else "No Holiday",
            "Yes" if operating else "No",
        ]
    return rows


class DomainTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)

    def load_rows(self, task, rows, *, include_test=True):
        spec = domain.PROVENANCE[task]
        raw = ("\n".join([domain._HEADERS[task], *[",".join(map(str, row)) for row in rows]]) + "\n").encode()
        path = self.cache / f"uci-{spec['url'].split('/')[-2]}.csv"
        path.write_bytes(raw)
        with patch.dict(spec, {"sha256": hashlib.sha256(raw).hexdigest()}):
            return domain.load_domain(task, self.cache, include_test=include_test)

    def test_bike_exact_hour_calendar_splits_and_prior_weather(self):
        rows = _bike_rows()
        full = self.load_rows("bike", rows)
        self.assertEqual(tuple(full.features), domain.FEATURES["bike"])
        self.assertTrue(full.target.index.equals(full.features.index))
        self.assertTrue(np.isfinite(full.features.to_numpy()).all())
        labels = pd.Series(full.split, index=full.features.index)
        for timestamp, split in [
            ("2012-03-31 23:00", "train"),
            ("2012-04-01 00:00", "valid"),
            ("2012-07-31 23:00", "valid"),
            ("2012-08-01 00:00", "test"),
        ]:
            with self.subTest(timestamp=timestamp):
                self.assertEqual(labels.loc[timestamp], split)
        for unavailable in ["2012-07-31 01:00", "2012-07-31 02:00", "2012-07-31 03:00", "2012-08-01 02:00"]:
            self.assertNotIn(pd.Timestamp(unavailable), full.features.index)
        self.assertIn(pd.Timestamp("2012-07-31 04:00"), full.features.index)
        stamp = pd.Timestamp("2012-08-01")
        age = stamp - pd.Timestamp("2011-01-01")
        hour_count = age // pd.Timedelta(hours=1)
        at = full.features.loc[stamp]
        np.testing.assert_array_equal(at.iloc[:5].to_numpy(), [0, 3, 8, 1, age.days])
        for lag in (1, 2, 24, 25, 168, 169):
            self.assertEqual(at[f"lag{lag}"], hour_count - lag)
        np.testing.assert_allclose(at[["temp1", "hum1", "wind1"]], (hour_count - 1) / np.array([10000, 20000, 30000]))
        np.testing.assert_array_equal(
            full.groups, (full.features.index.normalize() - pd.Timestamp("2011-01-01")).days // 7
        )
        self.assertEqual(full.target.loc[stamp], hour_count)

        modified = [list(row) for row in rows]
        for row in modified:
            if row[1] >= "2012-08-01":
                row[10], row[12], row[13], row[-1] = 0, 0, 0, 99999
        perturbed = self.load_rows("bike", modified)
        pd.testing.assert_frame_equal(full.features.loc[:stamp], perturbed.features.loc[:stamp])
        self.assertNotEqual(full.target.loc[stamp], perturbed.target.loc[stamp])

    def test_development_omits_bike_holdout_before_numeric_parsing(self):
        rows = _bike_rows()
        dev = self.load_rows("bike", rows, include_test=False)
        for row in rows:
            if row[1] >= "2012-08-01":
                row[10], row[-1] = "sealed weather", "sealed target"
        sealed = self.load_rows("bike", rows, include_test=False)
        self.assertLess(sealed.features.index[-1], pd.Timestamp("2012-08-01"))
        pd.testing.assert_frame_equal(dev.features, sealed.features)
        pd.testing.assert_series_equal(dev.target, sealed.target)
        with self.assertRaises(ValueError):
            self.load_rows("bike", rows)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load_rows("bike", [rows[0], *rows], include_test=False)

    def test_seoul_prior_units_holidays_shutdown_and_boundaries(self):
        rows = _seoul_fixture()
        full = self.load_rows("seoul", rows.values())
        self.assertEqual(
            tuple(full.features), (*domain.FEATURES["bike"], "visibility1", "dew1", "solar1", "rain1", "snow1")
        )
        self.assertTrue(full.features.index.equals(full.target.index))
        labels = pd.Series(full.split, index=full.features.index)
        for stamp, split in [
            ("2018-06-30 23:00", "train"),
            ("2018-07-01 00:00", "valid"),
            ("2018-08-31 23:00", "valid"),
            ("2018-09-01 00:00", "test"),
        ]:
            with self.subTest(stamp=stamp):
                self.assertEqual(labels.loc[stamp], split)
        for stamp, dow, workday in [
            ("2018-08-26 12:00", 0, 0),
            ("2018-08-27 12:00", 1, 0),
            ("2018-08-28 12:00", 2, 1),
        ]:
            np.testing.assert_array_equal(full.features.loc[stamp, ["dow", "workday"]], [dow, workday])
        for stamp in ("2018-08-28 04:00", "2018-08-28 05:00", "2018-08-29 04:00"):
            self.assertNotIn(pd.Timestamp(stamp), full.features.index)
        stamp = pd.Timestamp("2018-09-01")
        prior = rows[stamp - pd.Timedelta(hours=1)]
        np.testing.assert_allclose(full.features.loc[stamp].iloc[11:], prior[3:11])
        for lag in (1, 2, 24, 25, 168, 169):
            self.assertEqual(full.features.loc[stamp, f"lag{lag}"], rows[stamp - pd.Timedelta(hours=lag)][1])
        self.assertEqual(full.target.loc["2018-08-29 12:00"], 0)
        self.assertEqual(full.features.loc["2018-08-29 13:00", "lag1"], 0)
        days = (full.features.index.normalize() - pd.Timestamp("2017-12-01")).days
        np.testing.assert_array_equal(full.features.trend, days)
        np.testing.assert_array_equal(full.groups, days // 7)
        # The operation label is unavailable as a feature and never gates a target hour.
        for row in rows.values():
            row[-1] = "No" if row[-1] == "Yes" else "Yes"
        toggled = self.load_rows("seoul", rows.values())
        pd.testing.assert_frame_equal(toggled.features, full.features)
        pd.testing.assert_series_equal(toggled.target, full.target)

    def test_seoul_cutoff_stops_before_count_and_contemporaneous_weather(self):
        rows = _seoul_fixture()
        full = self.load_rows("seoul", rows.values())
        stamp = pd.Timestamp("2018-09-01")
        for time, row in rows.items():
            if time >= stamp:
                row[1] = 123450
                row[3:11] = [999] * 8
        changed = self.load_rows("seoul", rows.values())
        pd.testing.assert_frame_equal(full.features.loc[:stamp], changed.features.loc[:stamp])
        self.assertNotEqual(full.target.loc[stamp], changed.target.loc[stamp])
        self.assertEqual(changed.features.loc[stamp + pd.Timedelta(hours=1), "lag1"], 123450)
        for time, row in rows.items():
            if time >= stamp:
                row[1], row[3] = "sealed count", "sealed temperature"
        dev = self.load_rows("seoul", rows.values(), include_test=False)
        pd.testing.assert_frame_equal(dev.features, full.features.loc[full.split != "test"])
        pd.testing.assert_series_equal(dev.target, full.target.loc[full.split != "test"])
        # Only the first date is needed to identify the embargoed period, even on a malformed next record.
        stream = BytesIO(b"31/8/2018,stub\n1/9/2018,still unread")
        self.assertEqual(list(domain._seoul_rows(stream, date(2018, 8, 31))), [b"31/8/2018,stub\n"])
        self.assertEqual(stream.read(), b"still unread")

    def test_group_splits_are_exact_disjoint_order_independent_and_target_free(self):
        for task in ("concrete", "airfoil"):
            with self.subTest(task=task):
                rows, groups = _physical_rows(task)
                ordered = sorted(set(groups))
                boundaries = dict(zip(ordered, ["train"] * 6 + ["valid"] * 2 + ["test"] * 3, strict=True))
                expected = [boundaries[group] for group in groups]
                full = self.load_rows(task, rows)
                self.assertEqual(tuple(full.features), domain.FEATURES[task])
                self.assertTrue(full.target.index.equals(full.features.index))
                np.testing.assert_array_equal(full.groups, groups)
                np.testing.assert_array_equal(full.split, expected)
                np.testing.assert_array_equal(full.target, [float(row[-1]) for row in rows])
                shuffled = self.load_rows(task, rows[::-1])
                np.testing.assert_array_equal(shuffled.groups, full.groups[::-1])
                np.testing.assert_array_equal(shuffled.split, full.split[::-1])

                for row, split in zip(rows, expected, strict=True):
                    if split == "test":
                        row[-1] = "non-numeric sealed target"
                dev = self.load_rows(task, rows, include_test=False)
                admitted = full.split != "test"
                pd.testing.assert_frame_equal(dev.features, full.features.loc[admitted])
                pd.testing.assert_series_equal(dev.target, full.target.loc[admitted])
                np.testing.assert_array_equal(dev.split, full.split[admitted])
                np.testing.assert_array_equal(dev.groups, full.groups[admitted])
                with self.assertRaises(ValueError):
                    self.load_rows(task, rows)

    def test_cached_bytes_and_task_name_are_checked(self):
        (self.cache / "uci-165.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            domain.load_domain("concrete", self.cache)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            domain.load_domain("absent", self.cache)
