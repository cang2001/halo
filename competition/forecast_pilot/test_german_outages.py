"""Exercise the point-in-time and unit-count conventions for German outage activity."""

import hashlib

import pandas as pd
import pytest

from competition.forecast_pilot import german_outages as outages


def _archive(tmp_path, monkeypatch, rows):
    path = tmp_path / outages._FILENAME
    frame = pd.DataFrame(rows, columns=["DateTime", "Event_eex_real_time", "Event_eex_ex_post"])
    frame["DateTime"] = pd.to_datetime(frame["DateTime"])
    frame.to_parquet(path, index=False)
    monkeypatch.setattr(outages, "_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


def test_prior_local_morning_dst_and_event_union(tmp_path, monkeypatch):
    _archive(
        tmp_path,
        monkeypatch,
        [
            ("2016-03-26 09:00", "A;B", "ex-post"),
            ("2016-03-26 09:00", " B ; A; ", "second revision"),
            ("2016-03-27 08:00", "C", "other"),
            ("2016-03-27 09:00", "later;wrong;hour", ""),
            ("2016-10-29 08:00", "", "retrospective outage"),
            ("2016-10-30 08:00", "earlier", ""),
            ("2016-10-30 09:00", "D;E;F", ""),
            ("2016-10-30 10:00", "after;cutoff", ""),
        ],
    )
    slots = pd.to_datetime(
        ["2016-03-27 02:00", "2016-03-27 12:00", "2016-03-28 02:00", "2016-10-30 02:00", "2016-10-31 02:00"]
    )
    result = outages.load_outage_feature(tmp_path, slots)
    pd.testing.assert_series_equal(result, pd.Series([2, 2, 1, 0, 3], index=slots, name="outages"))


def test_absent_hour_and_all_null_are_unknown(tmp_path, monkeypatch):
    _archive(tmp_path, monkeypatch, [("2016-01-10 09:00", None, "future-only")])
    for delivery in ("2016-01-11", "2016-01-12"):
        with pytest.raises(ValueError, match="No EEX observation"):
            outages.load_outage_feature(tmp_path, pd.to_datetime([delivery]))


def test_detects_modified_archive_before_reading(tmp_path):
    (tmp_path / outages._FILENAME).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        outages.load_outage_feature(tmp_path, pd.to_datetime(["2016-03-27"]))
