"""Exact-clock lags, duplicate traffic reports and embargoed targets."""

import csv
import hashlib
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from competition.forecast_pilot import suite_timeseries as time_tasks


def _appliance_rows():
    days = pd.date_range("2016-03-23", "2016-04-02", freq="10min").union(
        pd.date_range("2016-04-21", "2016-05-02", freq="10min")
    )
    return [
        {"date": stamp, "Appliances": i, "lights": i + 1, "T1": i + 2, "RH_1": i + 3, "T6": i + 4}
        for i, stamp in enumerate(days)
        if stamp != pd.Timestamp("2016-04-29 02:00")
    ]


def _traffic_rows():
    days = pd.date_range("2016-12-20", "2017-01-02").union(pd.date_range("2017-12-20", "2018-01-03"))
    rows = []
    for i, day in enumerate(days):
        for hour in (14, 15, 16, 17):
            stamp = day + pd.Timedelta(hours=hour)
            if stamp == pd.Timestamp("2017-12-29 14:00"):
                continue
            row = {
                "date_time": stamp,
                "traffic_volume": i * 24 + hour,
                "temp": 273 + i,
                "rain_1h": 2,
                "clouds_all": 30,
                "weather_description": "rain, mist",
            }
            rows.append(row)
            if stamp == pd.Timestamp("2017-12-31 15:00"):
                rows.append({**row, "temp": row["temp"] + 20, "rain_1h": 8, "clouds_all": 70})
            if stamp == pd.Timestamp("2017-12-30 15:00"):
                rows.append({**row, "traffic_volume": row["traffic_volume"] + 5})
    return rows


def _weekly_rows():
    return [
        {"date": stamp.strftime("%Y%m%d"), "co2": "" if stamp == pd.Timestamp("1992-12-12") else 310 + i * 0.1}
        for i, stamp in enumerate(pd.date_range("1983-12-03", "1993-03-13", freq="7D"))
        if stamp != pd.Timestamp("1991-12-07")
    ]


class TimeTaskTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)

    def load(self, task, rows, include_test=True):
        buf = StringIO(newline="")
        writer = csv.DictWriter(buf, time_tasks._HEADERS[task].split(","))
        writer.writeheader()
        writer.writerows(rows)
        raw = buf.getvalue().encode()
        spec = time_tasks.TIME_SOURCES[task]
        (self.cache / spec["file"]).write_bytes(raw)
        with patch.dict(spec, {"sha256": hashlib.sha256(raw).hexdigest()}):
            data = time_tasks.load_time_task(task, self.cache, include_test=include_test)
        self.assertEqual(list(data.features), list(time_tasks.TIME_CARDS[task]["inputs"]))
        self.assertTrue(data.target.index.equals(data.features.index))
        self.assertTrue(np.isfinite(data.features.to_numpy()).all())
        return data

    def test_appliances_exact_sensor_time_count_and_day_groups(self):
        rows = _appliance_rows()
        data = self.load("appliances", rows)
        compact = self.load("appliances", [{**row, "date": row["date"].strftime("%Y-%m-%d%H:%M:%S")} for row in rows])
        pd.testing.assert_frame_equal(compact.features, data.features)
        pd.testing.assert_series_equal(compact.target, data.target)
        lookup = {r["date"]: r for r in rows}
        stamp = pd.Timestamp("2016-05-01")
        at = data.features.loc[stamp]
        np.testing.assert_allclose(at[["sday", "cday", "weekend"]], [0, 1, 1])
        for lag in (1, 6, 144, 1008):
            self.assertEqual(at[f"lag{lag}"], lookup[stamp - pd.Timedelta(minutes=10 * lag)]["Appliances"])
        previous = lookup[stamp - pd.Timedelta(minutes=10)]
        np.testing.assert_allclose(
            at[["light1", "ktemp1", "krh1", "out1"]], [previous[k] for k in ("lights", "T1", "RH_1", "T6")]
        )
        self.assertNotIn(pd.Timestamp("2016-04-29 02:10"), data.features.index)
        split = pd.Series(data.split, index=data.features.index)
        self.assertEqual(split.loc["2016-03-31 23:50"], "train")
        self.assertEqual(split.loc["2016-04-01 00:00"], "valid")
        self.assertEqual(split.loc[stamp], "test")
        np.testing.assert_array_equal(data.groups, (data.features.index.normalize() - pd.Timestamp("2016-01-01")).days)
        lookup[stamp]["Appliances"], lookup[stamp]["T1"] = 89999, 79999
        changed = self.load("appliances", rows)
        pd.testing.assert_series_equal(changed.features.loc[stamp], at)
        self.assertEqual(changed.features.loc[stamp + pd.Timedelta(minutes=10), "lag1"], 89999)

    def test_traffic_deduplication_forecast_hour_and_lags(self):
        rows = _traffic_rows()
        data = self.load("traffic", rows)
        stamp = pd.Timestamp("2017-12-31 16:00")
        at = data.features.loc[stamp]
        self.assertTrue((data.features.index.hour == 16).all())
        self.assertTrue(data.features.index.is_unique)
        for lag in (1, 2, 24, 168):
            prev = next(r for r in rows if r["date_time"] == stamp - pd.Timedelta(hours=lag))
            self.assertEqual(at[f"lag{lag}"], prev["traffic_volume"])
        source = [r for r in rows if r["date_time"] == stamp - pd.Timedelta(hours=1)]
        self.assertEqual(at.temp1, np.mean([r["temp"] for r in source]))
        np.testing.assert_allclose(at[["rain1", "cloud1"]], [5, 50])
        self.assertNotIn(pd.Timestamp("2017-12-29 16:00"), data.features.index)
        self.assertNotIn(pd.Timestamp("2017-12-30 16:00"), data.features.index)
        split = pd.Series(data.split, index=data.features.index)
        self.assertEqual(split.loc["2016-12-31 16:00"], "train")
        self.assertEqual(split.loc[stamp], "valid")
        self.assertEqual(split.loc["2018-01-01 16:00"], "test")
        np.testing.assert_array_equal(
            data.groups, (data.features.index.normalize() - pd.Timestamp("2012-01-01")).days // 7
        )
        data2 = self.load("traffic", rows[::-1])
        pd.testing.assert_frame_equal(data.features, data2.features)
        pd.testing.assert_series_equal(data.target, data2.target)

    def test_co2_missing_source_weeks_and_readings_are_never_interpolated(self):
        rows = _weekly_rows()
        data = self.load("co2", rows)
        lookup = {pd.Timestamp(r["date"]): r["co2"] for r in rows}
        for invalid in ("1991-12-14", "1992-12-12", "1992-12-19", "1992-12-26"):
            self.assertNotIn(pd.Timestamp(invalid), data.features.index)
        stamp = pd.Timestamp("1993-01-02")
        at = data.features.loc[stamp]
        for lag in (1, 2, 4, 13, 26, 52, 53):
            self.assertEqual(at[f"lag{lag}"], lookup[stamp - pd.Timedelta(weeks=lag)])
        np.testing.assert_allclose(at[["syear", "cyear"]], [np.sin(2 * np.pi / 365), np.cos(2 * np.pi / 365)])
        self.assertEqual(at.trend, (stamp - pd.Timestamp("1958-01-04")).days // 7)
        np.testing.assert_array_equal(data.groups, (data.features.index - pd.Timestamp("1958-01-04")).days // 91)
        split = pd.Series(data.split, index=data.features.index)
        self.assertEqual(split.loc["1985-12-28"], "train")
        self.assertEqual(split.loc["1986-01-04"], "valid")
        self.assertEqual(split.loc[stamp], "test")

    def test_dev_matches_full_prefix_and_leaves_test_target_unparsed(self):
        cases = [
            ("appliances", _appliance_rows(), "date", "Appliances", "2016-05-01", b"2016-05-01 00:00:00,"),
            (
                "traffic",
                _traffic_rows(),
                "date_time",
                "traffic_volume",
                "2018-01-01",
                b'None,278,0,0,10,Rain,"rain, mist",2018-01-01 15:00:00,',
            ),
            ("co2", _weekly_rows(), "date", "co2", "1993-01-01", b"19930102,"),
        ]
        for task, rows, time_col, target_col, cutoff, prefix in cases:
            with self.subTest(task=task):
                full = self.load(task, rows)
                for r in rows:
                    if pd.Timestamp(r[time_col]) >= pd.Timestamp(cutoff):
                        r[target_col] = "sealed"
                admitted = full.split != "test"
                dev = self.load(task, rows, include_test=False)
                pd.testing.assert_frame_equal(dev.features, full.features.loc[admitted])
                pd.testing.assert_series_equal(dev.target, full.target.loc[admitted])
                np.testing.assert_array_equal(dev.groups, full.groups[admitted])
                stream = BytesIO(prefix + b"unread target\n")
                self.assertEqual(list(time_tasks._before_test(stream, task)), [])
                self.assertEqual(stream.read(), b"unread target\n")

    def test_corrupt_cache_rejected(self):
        (self.cache / time_tasks.TIME_SOURCES["co2"]["file"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            time_tasks.load_time_task("co2", self.cache, include_test=False)
