"""Exercise per-station, prior-day air-quality features and complete-day peak targets."""

import hashlib
from datetime import date
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import beijing_air as air


def _fixture(cache, monkeypatch, *, bad=None):
    header = b"No,year,month,day,hour,PM2.5,PM10,SO2,NO2,CO,O3,TEMP,PRES,DEWP,RAIN,wd,WSPM,station\n"
    nested = BytesIO()
    with ZipFile(nested, "w") as z:
        for number, station in enumerate(air.STATIONS):
            body = bytearray(header)
            for day in range(1, 6):
                for hour in range(24):
                    if station == "Aotizhongxin" and (day == 4 or (day == 3 and hour == 23)):
                        continue
                    pulse = 60 if (day == 1 and hour >= 21) or (day == 2 and hour < 3) else 0
                    no2 = "NA" if day == 1 and hour >= 18 else "8"
                    pres = "NA" if day == 1 and hour >= 17 else "990"
                    rain = "NA" if day == 1 and hour == 1 else "2"
                    data = [day * 24 + hour, 2013, 3, day, hour, pulse + 100 * number, 12, 0, no2, 0, 0, 6]
                    data.extend([pres, 3, rain, "N", 4, station])
                    if bad == "wrong station" and day == 2 and hour == 0:
                        data[-1] = "another site"
                    row = (",".join(map(str, data)) + "\n").encode()
                    body.extend(row)
                    if bad == "duplicate" and day == 2 and hour == 0:
                        body.extend(row)
            # Numerical parsing or text decoding of a later date would fail.
            body.extend(b"121,2013,3,6,0,\xff\n")
            z.writestr(f"raw/PRSA_Data_{station}_20130301-20170228.csv", body)
    outer = BytesIO()
    with ZipFile(outer, "w") as z:
        z.writestr(air._INNER, nested.getvalue())
        z.writestr("test.csv", b"unrelated\xff")
    payload = outer.getvalue()
    (cache / air._FILE).write_bytes(payload)
    monkeypatch.setattr(air, "_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(air, "_INNER_SHA256", hashlib.sha256(nested.getvalue()).hexdigest())


def test_peaks_never_cross_days_or_stations_and_features_lag(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    panels = air.load_air(tmp_path, "2013-03-05")
    prior = air.load_air(tmp_path, "2013-03-02")
    assert tuple(panels) == ("Aotizhongxin", "Changping", "Dingling")
    for number, station in enumerate(panels):
        frame = panels[station]
        assert list(frame) == [*air.INPUTS, "target"]
        assert frame.index.equals(pd.date_range("2013-03-01", periods=5))
        assert frame.loc["2013-03-01", list(air.INPUTS)].isna().all()
        assert frame.loc["2013-03-01", "target"] == frame.loc["2013-03-02", "target"] == 30 + 100 * number
        assert frame.loc["2013-03-02", "pm"] == 7.5 + 100 * number
        assert frame.loc["2013-03-02", "peak"] == 30 + 100 * number
        assert frame.loc["2013-03-02", "last"] == 60 + 100 * number
        pd.testing.assert_frame_equal(prior[station], frame.iloc[:2])


def test_observation_thresholds_and_lags_across_missing_dates(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    frame = air.load_air(tmp_path, "2013-03-05")["Aotizhongxin"]
    assert frame.loc["2013-03-02", "no2"] == 8  # 18 known hours.
    assert np.isnan(frame.loc["2013-03-02", "pres"])  # 17 known hours.
    assert np.isnan(frame.loc["2013-03-02", "rain"]) and frame.loc["2013-03-03", "rain"] == 48
    assert frame.loc["2013-03-03":"2013-03-04", "target"].isna().all()
    assert frame.loc["2013-03-04", ["last", "peak", "rain"]].isna().all()
    assert frame.loc["2013-03-04", "pm"] == 0
    assert frame.loc["2013-03-05", list(air.INPUTS)].isna().all()


@pytest.mark.parametrize(("bad", "message"), [("duplicate", "Duplicate"), ("wrong station", "Invalid station")])
def test_rejects_ambiguous_hourly_records(tmp_path, monkeypatch, bad, message):
    _fixture(tmp_path, monkeypatch, bad=bad)
    with pytest.raises(ValueError, match=message):
        air.load_air(tmp_path, "2013-03-03")


def test_cached_archive_must_match_pinned_digest(tmp_path):
    (tmp_path / air._FILE).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        air.load_air(tmp_path, "2013-03-01")


def test_numeric_reader_stops_before_later_hour_or_observation():
    first = b"24,2013,3,1,23,55\n"
    after_cutoff = b"25,2013,3,2,"
    stream = BytesIO(first + after_cutoff + b"0,\xff\n")
    assert list(air._through_date(stream, date(2013, 3, 1))) == [first]
    assert stream.tell() == len(first + after_cutoff)
