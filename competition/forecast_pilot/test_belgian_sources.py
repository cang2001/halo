"""Verify the forecast origins, CSV schemas and delivery-slot alignment used in Belgium."""

import hashlib

import pandas as pd
import pytest

from competition.forecast_pilot import belgian_sources as sources


def _files(tmp_path, monkeypatch, *, change=None):
    by_name = {
        "BE.csv": ("Date, Prices, Generation forecast, System load forecast", "1,12,15"),
        "FR.csv": ("Date, Prices, Generation forecast, System load forecast", "9,unused,unused"),
        "DE.csv": (",Price,Ampirion Load Forecast,PV+Wind Forecast", "unused,unused,7"),
    }
    slots = pd.date_range(sources.FIRST_DAY, periods=24, freq="h")
    payloads = {}
    for name, (header, values) in by_name.items():
        rows = [f"{slot:%Y-%m-%d %H:%M:%S},{values}\n".encode() for slot in slots]
        if change and name == "BE.csv":
            header, rows = change(header, rows)
        payloads[name] = (
            (header + "\n").encode() + b"2012-01-08 23:00:00,\xff\n" + b"".join(rows) + b"2012-01-10 00:00:00,\xff\n"
        )
    monkeypatch.setattr(
        sources,
        "_FILES",
        {name: (hashlib.sha256(body).hexdigest(), *sources._FILES[name][1:]) for name, body in payloads.items()},
    )
    monkeypatch.setattr(sources, "_snapshot", lambda url, cache: payloads[url.rsplit("/", 1)[-1]])
    return slots.rename("delivery_time")


def test_selects_only_requested_dates_and_physical_columns(tmp_path, monkeypatch):
    slots = _files(tmp_path, monkeypatch)
    panel = sources.load_panel(tmp_path, end=sources.FIRST_DAY)
    expected = pd.DataFrame(
        {"be_price": 1.0, "fr_price": 9.0, "fr_load": 15.0, "fr_generation": 12.0, "de_renewables": 7.0},
        index=slots,
    )
    pd.testing.assert_frame_equal(panel, expected, check_freq=False)
    monkeypatch.setattr(sources, "_snapshot", lambda *_: pytest.fail("verified sources should be reused"))
    pd.testing.assert_frame_equal(sources.load_panel(tmp_path, end=sources.FIRST_DAY), panel)
    (tmp_path / "FR.csv").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256 mismatch for FR"):
        sources.load_panel(tmp_path, end=sources.FIRST_DAY)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda header, rows: (header, rows[1:]), "hourly delivery slot"),
        (lambda header, rows: (header, [rows[0], *rows]), "hourly delivery slot"),
        (lambda header, rows: (header, [rows[0].replace(b",1,12,", b",inf,12,"), *rows[1:]]), "Nonfinite"),
        (lambda header, rows: (header.replace("Generation forecast", "Other"), rows), "header"),
    ],
)
def test_rejects_invalid_source_rows(tmp_path, monkeypatch, change, message):
    _files(tmp_path, monkeypatch, change=change)
    with pytest.raises(ValueError, match=message):
        sources.load_panel(tmp_path, end=sources.FIRST_DAY)
