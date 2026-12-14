"""Pinned UCI sources, prospective hourly inputs, and splits by physical design."""

import hashlib
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.sources import load_pinned_source

FEATURES = {
    "bike": (
        "hour",
        "dow",
        "month",
        "workday",
        "trend",
        "lag1",
        "lag2",
        "lag24",
        "lag25",
        "lag168",
        "lag169",
        "temp1",
        "hum1",
        "wind1",
    ),
    "concrete": ("cement", "slag", "ash", "water", "plastic", "coarse", "fine", "age"),
    "airfoil": ("frequency", "angle", "chord", "speed", "thickness"),
}
FEATURES["seoul"] = (*FEATURES["bike"], "visibility1", "dew1", "solar1", "rain1", "snow1")
_HEADERS = {
    "bike": "instant,dteday,season,yr,mnth,hr,holiday,weekday,workingday,weathersit,temp,atemp,hum,windspeed,casual,registered,cnt",
    "concrete": "Cement,Blast Furnace Slag,Fly Ash,Water,Superplasticizer,Coarse Aggregate,Fine Aggregate,Age,Concrete compressive strength",
    "airfoil": "frequency,attack-angle,chord-length,free-stream-velocity,suction-side-displacement-thickness,scaled-sound-pressure",
    "seoul": (
        "Date,Rented Bike Count,Hour,Temperature,Humidity,Wind speed,Visibility,Dew point temperature,"
        "Solar Radiation,Rainfall,Snowfall,Seasons,Holiday,Functioning Day"
    ),
}
PROVENANCE = {
    "bike": {
        "url": "https://archive.ics.uci.edu/static/public/275/data.csv",
        "sha256": "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
        "citation": "Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5W894",
        "license": "CC BY 4.0",
        "measurement": "Capital Bikeshare hourly rental count. Weather uses the publisher's normalized scales.",
        "time": "Local date and hour labels have no UTC offset. Each forecast uses observations through the preceding labeled hour.",
    },
    "concrete": {
        "url": "https://archive.ics.uci.edu/static/public/165/data.csv",
        "sha256": "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af",
        "citation": "Yeh, I. (1998). Concrete Compressive Strength. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5PK67",
        "license": "CC BY 4.0",
        "measurement": "Compressive strength in MPa, the seven mixture ingredients in kg/m³ and age in days.",
    },
    "airfoil": {
        "url": "https://archive.ics.uci.edu/static/public/291/data.csv",
        "sha256": "0beffa51c5b1493960d046c7d512a67d06a7884df6db599408087ee2fc2fc18a",
        "citation": "Brooks, T., Pope, D., & Marcolini, M. (1989). Airfoil Self-Noise. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5VW2C",
        "license": "CC BY 4.0",
        "measurement": "Scaled sound pressure in dB, frequency in Hz, incidence in degrees, chord and displacement thickness in m, speed in m/s.",
    },
    "seoul": {
        "url": "https://archive.ics.uci.edu/static/public/560/data.csv",
        "sha256": "e392e3be042e7c0e58b48329a777206acb7f3400da95ee7cf405da5eb99d283e",
        "citation": "Easwaramoorthy, S. (2020). Seoul Bike Sharing Demand. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5F62R",
        "license": "CC BY 4.0",
        "release": "2020-02-29",
        "measurement": "Reported hourly rentals, including hours marked nonfunctional. Temperature and dew point in °C, "
        "humidity in %, wind in m/s, visibility in units of 10 m, solar radiation in MJ/m², rain in mm, snow in cm.",
        "time": "Seoul local dates use day/month/year and hours 0–23. Count and weather through the prior completed "
        "hour are assumed available. The archive supplies no publication times. Week blocks start on 2017-12-01.",
    },
}
_EPOCH = pd.Timestamp("2011-01-01")
_FIRST_VALID = pd.Timestamp("2012-04-01")
_FIRST_TEST = pd.Timestamp("2012-08-01")
_SEOUL_WEATHER = {
    "Temperature": "temp1",
    "Humidity": "hum1",
    "Wind speed": "wind1",
    "Visibility": "visibility1",
    "Dew point temperature": "dew1",
    "Solar Radiation": "solar1",
    "Rainfall": "rain1",
    "Snowfall": "snow1",
}


@dataclass(frozen=True)
class DomainData:
    features: pd.DataFrame
    target: pd.Series
    split: np.ndarray
    groups: np.ndarray


def calendar_pair(phase):
    """Give calendar features identical bytes across CPU math libraries, including zero."""
    return np.round(np.sin(phase), 12) + 0.0, np.round(np.cos(phase), 12) + 0.0


def _source(task: str, cache: Path) -> Path:
    spec = PROVENANCE[task]
    dataset_id = spec["url"].split("/")[-2]
    return load_pinned_source(cache, f"uci-{dataset_id}.csv", spec["url"], spec["sha256"])


def _header(stream, task):
    if stream.readline().decode("utf-8-sig").rstrip("\r\n") != _HEADERS[task]:
        raise ValueError(f"Unexpected UCI {task} schema")


def _bike(path, include_test):
    # Compare the ISO date before sending a row to the numeric CSV parser.
    last_day = b"2012-12-31" if include_test else b"2012-07-31"
    bounded = BytesIO()
    with path.open("rb") as stream:
        _header(stream, "bike")
        for line in stream:
            if line.split(b",", 2)[1] > last_day:
                break
            bounded.write(line)
    bounded.seek(0)
    fields = ("dteday", "hr", "workingday", "temp", "hum", "windspeed", "cnt")
    raw = pd.read_csv(bounded, names=_HEADERS["bike"].split(","), usecols=fields)
    if not raw.hr.isin(range(24)).all() or not raw.workingday.isin((0, 1)).all():
        raise ValueError("Invalid bike hour or workday")
    if not np.isfinite(raw.drop(columns="dteday").to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite observed bike count or weather")
    dates = pd.to_datetime(raw.dteday, format="%Y-%m-%d")
    clock = pd.DatetimeIndex(dates + pd.to_timedelta(raw.hr, unit="h"), name="forecast_time")
    return _hourly_demand(
        raw, clock, _EPOCH, _FIRST_VALID, _FIRST_TEST, {"temp": "temp1", "hum": "hum1", "windspeed": "wind1"}
    )


def _seoul_rows(stream, last_day):
    """Check the leading date before reading the count and weather in the remainder of a record."""
    while first := stream.read(1):
        prefix = bytearray(first)
        while (char := stream.read(1)) != b",":
            if not char or len(prefix) >= 10 or char in (b"\r", b"\n"):
                raise ValueError("Malformed Seoul date")
            prefix.extend(char)
        day, month, year = map(int, prefix.split(b"/"))
        if date(year, month, day) > last_day:
            return
        yield bytes(prefix) + b"," + stream.readline()


def _seoul(path, include_test):
    last_day = date(2018, 11, 30) if include_test else date(2018, 8, 31)
    bounded = BytesIO()
    with path.open("rb") as stream:
        _header(stream, "seoul")
        bounded.writelines(_seoul_rows(stream, last_day))
    bounded.seek(0)
    fields = ["Date", "Rented Bike Count", "Hour", "Holiday", *_SEOUL_WEATHER]
    raw = pd.read_csv(bounded, names=_HEADERS["seoul"].split(","), usecols=fields)
    if not raw.Hour.isin(range(24)).all() or not raw.Holiday.isin(("Holiday", "No Holiday")).all():
        raise ValueError("Invalid Seoul hour or holiday label")
    if not np.isfinite(raw[["Rented Bike Count", *_SEOUL_WEATHER]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite observed Seoul count or weather")
    dates = pd.to_datetime(raw.Date, format="%d/%m/%Y")
    clock = pd.DatetimeIndex(dates + pd.to_timedelta(raw.Hour, unit="h"), name="forecast_time")
    raw = raw.rename(columns={"Rented Bike Count": "cnt"})
    raw["workingday"] = ((dates.dt.dayofweek < 5) & raw.Holiday.eq("No Holiday")).astype(int)
    return _hourly_demand(
        raw, clock, pd.Timestamp("2017-12-01"), pd.Timestamp("2018-07-01"), pd.Timestamp("2018-09-01"), _SEOUL_WEATHER
    )


def _hourly_demand(raw, clock, epoch, first_valid, first_test, weather):
    if clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing or (clock < epoch).any():
        raise ValueError("Duplicate, unordered, or invalid bike hour")
    raw.index = clock
    trend = (clock.normalize() - epoch).days
    frame = pd.DataFrame(
        {
            "hour": clock.hour,
            "dow": (clock.dayofweek + 1) % 7,
            "month": clock.month,
            "workday": raw.workingday,
            "trend": trend,
        },
        index=clock,
    )
    for lag in (1, 2, 24, 25, 168, 169):
        frame[f"lag{lag}"] = raw.cnt.reindex(clock - pd.Timedelta(hours=lag)).to_numpy()
    previous_weather = raw[list(weather)].reindex(clock - pd.Timedelta(hours=1))
    frame[list(weather.values())] = previous_weather.to_numpy()
    frame = frame.dropna()
    split = np.where(frame.index < first_valid, "train", np.where(frame.index < first_test, "valid", "test"))
    target = raw.cnt.loc[frame.index].astype(float).rename("target")
    return DomainData(frame, target, split, frame.trend.to_numpy(dtype=np.int64) // 7)


def _decimal_key(value):
    """Canonical base-ten notation with signed zero and redundant fractional zeros removed."""
    plain = format(value, "f") if value else "0"
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def _grouped(task, path, include_test):
    columns = FEATURES[task]
    group_columns = slice(0, 7) if task == "concrete" else slice(1, 5)
    values, groups = [], []
    with path.open("rb") as stream:
        _header(stream, task)
        for line in stream:
            inputs = line[: line.rfind(b",")].decode("ascii").split(",")
            if len(inputs) != len(columns):
                raise ValueError(f"Unexpected UCI {task} row width")
            try:
                row = [Decimal(value) for value in inputs]
            except InvalidOperation as error:
                raise ValueError(f"Invalid UCI {task} input") from error
            if not all(value.is_finite() for value in row):
                raise ValueError(f"Nonfinite UCI {task} input")
            key = "|".join(_decimal_key(value) for value in row[group_columns])
            groups.append(hashlib.sha256(key.encode("ascii")).hexdigest())
            values.append([float(value) for value in row])
    frame = pd.DataFrame(values, columns=columns)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Nonfinite UCI {task} input")
    ordered = sorted(set(groups))
    cut_train, cut_valid = 3 * len(ordered) // 5, 4 * len(ordered) // 5
    labels = {g: "train" if i < cut_train else "valid" if i < cut_valid else "test" for i, g in enumerate(ordered)}
    groups = np.asarray(groups)
    split = np.asarray([labels[g] for g in groups])
    keep = (split != "test") | include_test
    # Only extract a numeric target after its design group's admission is known.
    with path.open("rb") as stream:
        _header(stream, task)
        y = [float(line.rsplit(b",", 1)[1]) for line, admitted in zip(stream, keep, strict=True) if admitted]
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite UCI {task} target")
    frame = frame.loc[keep]
    return DomainData(frame, pd.Series(y, index=frame.index, dtype=float, name="target"), split[keep], groups[keep])


def load_domain(task: str, cache_dir: Path, *, include_test: bool = True) -> DomainData:
    """Load source-order samples. Development mode excludes test outcomes before numeric extraction.

    Bike rows use exact elapsed hours on the archive's local clock. A missing referenced
    hour removes that prediction origin. Sunday is 0. Week blocks start on 2011-01-01
    for Capital Bikeshare and 2017-12-01 for Seoul.
    Other tasks rank SHA-256 digests of pipe-joined, canonical decimal design settings.
    """
    if task not in FEATURES:
        raise ValueError(f"Unknown UCI forecasting task {task!r}")
    if not isinstance(include_test, (bool, np.bool_)):
        raise ValueError("include_test must be a Boolean")
    path = _source(task, Path(cache_dir))
    if task == "seoul":
        return _seoul(path, include_test)
    return _bike(path, include_test) if task == "bike" else _grouped(task, path, include_test)
