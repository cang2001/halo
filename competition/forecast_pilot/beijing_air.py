"""Station-level, prior-day predictors and next-day six-hour PM2.5 peaks in Beijing."""

import csv
import hashlib
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from competition.forecast_pilot.sources import _snapshot, _write_atomic

STATIONS = ("Aotizhongxin", "Changping", "Dingling")
INPUTS = ("pm", "peak", "pm10", "no2", "temp", "dew", "wind", "rain", "pres", "last")
FIRST_DAY, DESIGN_END, LAST_DAY = "2013-03-01", "2016-02-29", "2017-02-28"
_FILE = "beijing-multisite-uci-501.zip"
_INNER = "PRSA2017_Data_20130301-20170228.zip"
_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
_INNER_SHA256 = "d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8"
_HEADER = [
    "No",
    "year",
    "month",
    "day",
    "hour",
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "wd",
    "WSPM",
    "station",
]
_CLOCK = ("year", "month", "day", "hour")
_MEANS = {"PM2.5": "pm", "PM10": "pm10", "NO2": "no2", "TEMP": "temp", "DEWP": "dew", "WSPM": "wind", "PRES": "pres"}
PROVENANCE = {
    "citation": "Chen, S. (2017). Beijing Multi-Site Air Quality. UCI Machine Learning Repository.",
    "doi": "https://doi.org/10.24432/C5RK5G",
    "dataset": "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality",
    "url": _URL,
    "sha256": _SHA256,
    "inner_member": _INNER,
    "inner_sha256": _INNER_SHA256,
    "license": "CC BY 4.0",
    "stations": STATIONS,
    "time": (
        "Treat the separate year/month/day/hour fields as local Beijing civil time (Asia/Shanghai, UTC+08). "
        "The source omits offsets and publication or revision timestamps. Forecast after D−1 observations are available."
    ),
    "timezone_source": "https://data.iana.org/time-zones/tzdb/asia",
    "pollutants": "Beijing Municipal Environmental Monitoring Center. Pollution concentrations are in µg/m³.",
    "weather": (
        "China Meteorological Administration observations at the nearest matched weather station. "
        "Temperature and dew point are in °C, wind speed in m/s, pressure in hPa and precipitation in mm."
    ),
}


def fetch_archive(cache: Path) -> Path:
    """Retrieve the UCI ZIP into an external cache and verify its pinned digest on every replay."""
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Place the air-quality archive outside the checkout")
    path = cache / _FILE
    cached = path.exists()
    raw = path.read_bytes() if cached else _snapshot(_URL, cache)
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("UCI air-quality archive SHA-256 mismatch")
    if not cached:
        _write_atomic(path, raw)
    return path


def _member(archive, name):
    matches = [member for member in archive.infolist() if Path(member.filename).name == name and not member.is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member named {name}")
    return matches[0]


def _through_date(stream, stop):
    """Yield only permitted rows, stopping at the date prefix of the first later record."""
    while first := stream.read(1):
        prefix = bytearray(first)
        while prefix.count(b",") < 4:
            char = stream.read(1)
            if not char or char in {b"\n", b"\r"} or len(prefix) > 32:
                raise ValueError("Malformed UCI row number or local date")
            prefix.extend(char)
        _, y, m, d, _ = prefix.split(b",")
        if date(int(y), int(m), int(d)) > stop:
            return
        yield bytes(prefix) + stream.readline()


def _hourly(archive, station, stop, clock):
    filename = f"PRSA_Data_{station}_20130301-20170228.csv"
    bounded = BytesIO()
    with archive.open(_member(archive, filename)) as stream:
        header = stream.readline()
        if next(csv.reader([header.decode("utf-8-sig")])) != _HEADER:
            raise ValueError(f"Unexpected UCI hourly schema for {station}")
        bounded.write(header)
        bounded.writelines(_through_date(stream, stop))
    bounded.seek(0)
    fields = [*_CLOCK, *_MEANS, "RAIN", "station"]
    frame = pd.read_csv(bounded, usecols=fields, na_values=["NA", ""], keep_default_na=False)
    if not frame["station"].eq(station).all() or not frame["hour"].isin(range(24)).all():
        raise ValueError(f"Invalid station or hour in {station}")
    stamps = pd.DatetimeIndex(pd.to_datetime(frame[list(_CLOCK)]))
    if stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing or not stamps.isin(clock).all():
        raise ValueError(f"Duplicate, unordered or unexpected local timestamp in {station}")
    values = frame[[*_MEANS, "RAIN"]].astype(float).set_axis(stamps, axis=0)
    if np.isinf(values.to_numpy()).any():
        raise ValueError(f"Infinite hourly observation in {station}")
    return values.reindex(clock)


def _daily(hourly):
    observed = hourly[list(_MEANS)].rename(columns=_MEANS).resample("D")
    summaries = observed.mean().where(observed.count() >= 18)
    pm = hourly["PM2.5"].to_numpy().reshape(-1, 24)
    windows = np.lib.stride_tricks.sliding_window_view(pm, 6, axis=1)
    # Ordinary max propagates a missing hour through any window containing it.
    peak = windows.mean(axis=2).max(axis=1)
    summaries["peak"] = peak
    summaries["rain"] = hourly["RAIN"].resample("D").sum(min_count=24)
    summaries["last"] = pm[:, -1]
    result = summaries.loc[:, list(INPUTS)].shift(1)
    result["target"] = peak
    return result.rename_axis("delivery_day")


def load_air(cache: Path, end: str = DESIGN_END) -> dict[str, pd.DataFrame]:
    """Return one full local-day calendar per station, with D−1 features and a complete-day D target."""
    if not isinstance(end, str) or date.fromisoformat(end).isoformat() != end or not FIRST_DAY <= end <= LAST_DAY:
        raise ValueError(f"Supply an inclusive ISO date between {FIRST_DAY} and {LAST_DAY}")
    stop = date.fromisoformat(end)
    clock = pd.date_range(FIRST_DAY, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    with ZipFile(fetch_archive(cache)) as outer:
        raw = outer.read(_member(outer, _INNER))
    if hashlib.sha256(raw).hexdigest() != _INNER_SHA256:
        raise ValueError("Nested station archive SHA-256 mismatch")
    with ZipFile(BytesIO(raw)) as stations:
        return {station: _daily(_hourly(stations, station, stop, clock)) for station in STATIONS}
