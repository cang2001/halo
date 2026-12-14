"""Chronological short-horizon forecasts with exact calendar lags and pinned public sources."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.domain_data import DomainData, calendar_pair
from competition.forecast_pilot.sources import load_pinned_source

TIME_CARDS = {
    "appliances": {
        "title": "Belgian household appliance energy",
        "description": "Predict appliance energy (Wh) for the next ten-minute interval in one instrumented home. "
        "Meter and local sensor inputs end with the previous completed interval.",
        "inputs": {
            "sday": "sine of target local time of day, with midnight at phase zero",
            "cday": "cosine of target local time of day, with midnight at phase zero",
            "weekend": "1 on Saturday or Sunday at the target time, otherwise 0",
            "lag1": "appliance energy (Wh) one ten-minute interval before the target",
            "lag6": "appliance energy (Wh) six intervals before the target",
            "lag144": "appliance energy (Wh) at the same local time one day earlier",
            "lag1008": "appliance energy (Wh) at the same local time seven days earlier",
            "light1": "lighting energy (Wh) in the previous interval",
            "ktemp1": "kitchen temperature (°C) in the previous interval",
            "krh1": "kitchen relative humidity (%) in the previous interval",
            "out1": "north-side outdoor sensor temperature (°C) in the previous interval",
        },
        "naive": ["lag1", "lag144", "lag1008"],
        "split": "Train through 2016-03-31, validate in April 2016, test in May 2016.",
        "clusters": "Local calendar days anchored on 2016-01-01.",
        "url": "https://doi.org/10.24432/C5VC8G",
        "domain": "Household energy",
    },
    "traffic": {
        "title": "Minneapolis–Saint Paul afternoon interstate traffic",
        "description": "Predict the 16:00 local westbound I-94 traffic volume (vehicles in the hour) for each day "
        "using observations through the 15:00 hour at the same station.",
        "inputs": {
            "sweek": "sine of the target weekday, with Monday at phase zero",
            "cweek": "cosine of the target weekday, with Monday at phase zero",
            "weekend": "1 on Saturday or Sunday, otherwise 0",
            "syear": "sine of the target date's fraction through its calendar year",
            "cyear": "cosine of the target date's fraction through its calendar year",
            "lag1": "westbound volume (vehicles/hour) at 15:00 on the target day",
            "lag2": "westbound volume (vehicles/hour) at 14:00 on the target day",
            "lag24": "westbound volume (vehicles/hour) at 16:00 one day earlier",
            "lag168": "westbound volume (vehicles/hour) at 16:00 seven days earlier",
            "temp1": "previous hour's mean temperature (K)",
            "rain1": "previous hour's rainfall (mm)",
            "cloud1": "previous hour's cloud cover (%)",
        },
        "naive": ["lag1", "lag24", "lag168"],
        "split": "Train through 2016-12-31, validate in 2017, test in the available part of 2018.",
        "clusters": "Seven-day contiguous blocks anchored on 2012-01-01.",
        "url": "https://doi.org/10.24432/C5X60B",
        "domain": "Road traffic",
    },
    "co2": {
        "title": "Mauna Loa weekly atmospheric carbon dioxide",
        "description": "Predict the next weekly atmospheric CO₂ concentration (ppmv) at Mauna Loa from previous "
        "weekly observations and the target date. Missing weekly measurements are never interpolated.",
        "inputs": {
            "trend": "weeks elapsed since 1958-01-04",
            "syear": "sine of the target date's fraction through its calendar year",
            "cyear": "cosine of the target date's fraction through its calendar year",
            "lag1": "CO₂ concentration (ppmv) exactly one week earlier",
            "lag2": "CO₂ concentration (ppmv) exactly two weeks earlier",
            "lag4": "CO₂ concentration (ppmv) exactly four weeks earlier",
            "lag13": "CO₂ concentration (ppmv) exactly thirteen weeks earlier",
            "lag26": "CO₂ concentration (ppmv) exactly twenty-six weeks earlier",
            "lag52": "CO₂ concentration (ppmv) exactly fifty-two weeks earlier",
            "lag53": "CO₂ concentration (ppmv) exactly fifty-three weeks earlier",
        },
        "naive": ["lag1", "lag52"],
        "split": "Train through 1985, validate 1986–1992, test 1993 through the archive's end in 2001.",
        "clusters": "Thirteen-week contiguous blocks anchored on 1958-01-04.",
        "url": "https://www.statsmodels.org/stable/datasets/generated/co2.html",
        "domain": "Atmospheric science",
    },
}

TIME_SOURCES = {
    "appliances": {
        "file": "uci-374.csv",
        "url": "https://archive.ics.uci.edu/static/public/374/data.csv",
        "sha256": "df49e914acd72504f1109bd9fdb4a6970cb0effc8c7e977c92f95295af350e24",
        "license": "CC BY 4.0",
        "citation": "Candanedo, L. (2017). Appliances Energy Prediction. UCI Machine Learning Repository.",
        "timing": "Meter and local sensor readings are 10-minute aggregates on the archive's clock. "
        "The previous completed interval is assumed available. Airport-series interpolation is avoided.",
    },
    "traffic": {
        "file": "uci-492.csv",
        "url": "https://archive.ics.uci.edu/static/public/492/data.csv",
        "sha256": "749c90d720360a4215bb15345526073c079ba4cc95e3fa558796d083f85fce9e",
        "license": "CC BY 4.0",
        "citation": "Hogue, J. (2019). Metro Interstate Traffic Volume. UCI Machine Learning Repository.",
        "timing": "Native local CST labels at Minnesota DOT ATR 301. Past-hour observations are assumed available. "
        "Repeated timestamps have one count if all reports agree, otherwise the count is missing. "
        "Numeric weather is the within-hour median of reports. Zero Kelvin is treated as missing.",
    },
    "co2": {
        "file": "statsmodels-co2-v0.14.5.csv",
        "url": "https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.5/statsmodels/datasets/co2/co2.csv",
        "sha256": "16695fa2786e53414e5a6b54767a3fdf5de99cfbc68617f69d1362d92776a92f",
        "license": "Public domain per statsmodels' dataset documentation.",
        "citation": "Keeling, C.D. and T.P. Whorf (2004), Scripps Institution of Oceanography / CDIAC, "
        "as distributed in statsmodels 0.14.5.",
        "timing": "The archive has weekly observations without publication or revision timestamps. "
        "Treat the preceding completed week's reading as available.",
    },
}
_HEADERS = {
    "appliances": "date,Appliances,lights,T1,RH_1,T2,RH_2,T3,RH_3,T4,RH_4,T5,RH_5,T6,RH_6,T7,RH_7,T8,RH_8,T9,RH_9,"
    "T_out,Press_mm_hg,RH_out,Windspeed,Visibility,Tdewpoint,rv1,rv2",
    "traffic": "holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,weather_description,date_time,traffic_volume",
    "co2": "date,co2",
}
_FIELDS = {
    "appliances": ["date", "Appliances", "lights", "T1", "RH_1", "T6"],
    "traffic": ["date_time", "traffic_volume", "temp", "rain_1h", "clouds_all"],
    "co2": ["date", "co2"],
}
# First validation date, first test date, group anchor, group size in days.
_SPLITS = {
    "appliances": ("2016-04-01", "2016-05-01", "2016-01-01", 1),
    "traffic": ("2017-01-01", "2018-01-01", "2012-01-01", 7),
    "co2": ("1986-01-01", "1993-01-01", "1958-01-04", 91),
}


def _before_test(stream, task):
    """Stop after the first test date field, before reading that record's count or concentration."""
    clock_position = 7 if task == "traffic" else 0
    cutoff = _SPLITS[task][1].encode()
    if task == "co2":
        cutoff = cutoff.replace(b"-", b"")
    while first := stream.read(1):
        prefix = bytearray()
        quoted, field, start, ch = False, 0, 0, first
        while ch:
            prefix.extend(ch)
            if ch == b'"':
                quoted = not quoted
            elif ch == b"," and not quoted:
                if field == clock_position:
                    break
                field += 1
                start = len(prefix)
            elif ch in (b"\r", b"\n") or len(prefix) > 4096:
                raise ValueError(f"Malformed date prefix in {task}")
            ch = stream.read(1)
        if not ch:
            raise ValueError(f"Incomplete date before the {task} target")
        clock = prefix[start:-1].strip(b'"')
        if clock[: len(cutoff)] >= cutoff:
            return
        yield bytes(prefix) + stream.readline()


def _observations(task, path, include_test):
    clock_name = _FIELDS[task][0]
    with path.open("rb") as stream:
        if stream.readline().decode("utf-8-sig").rstrip("\r\n") != _HEADERS[task]:
            raise ValueError(f"Unexpected source header for {task}")
        source = stream if include_test else BytesIO(b"".join(_before_test(stream, task)))
        raw = pd.read_csv(source, names=_HEADERS[task].split(","), usecols=_FIELDS[task], dtype={clock_name: str})
    date_format = "%Y%m%d" if task == "co2" else "%Y-%m-%d %H:%M:%S"
    labels = raw.pop(clock_name)
    if task == "appliances":
        # UCI's standardized CSV directly concatenates the ISO day and the zero-padded hour.
        labels = labels.where(labels.str.len() != 18, labels.str[:10] + " " + labels.str[10:])
    index = pd.DatetimeIndex(pd.to_datetime(labels, format=date_format), name="forecast_time")
    if index.hasnans or (task != "traffic" and (not index.is_unique or not index.is_monotonic_increasing)):
        raise ValueError(f"Duplicate, unordered or invalid {task} dates")
    if task == "co2" and not (index.dayofweek == 5).all():
        raise ValueError("Expected Saturday CO₂ week labels")
    freq = "10min" if task == "appliances" else "h"
    if task != "co2" and not index.equals(index.floor(freq)):
        raise ValueError(f"Off-grid {task} observation")
    raw.index = index
    raw = raw.astype(float)
    if np.isinf(raw.to_numpy()).any():
        raise ValueError(f"Infinite {task} observation")
    return raw


def _lags(frame, values, unit, lags):
    for lag in lags:
        frame[f"lag{lag}"] = values.reindex(frame.index - unit * lag).to_numpy()


def _prior_sensors(frame, raw, names, unit):
    frame[list(names.values())] = raw[list(names)].reindex(frame.index - unit).to_numpy()


def _annual(frame):
    dates = frame.index
    phase = 2 * np.pi * (dates.dayofyear - 1) / (365 + dates.is_leap_year.astype(int))
    frame["syear"], frame["cyear"] = calendar_pair(phase)


def _appliances(raw):
    step = pd.Timedelta(minutes=10)
    clock = raw.index
    phase = 2 * np.pi * (60 * clock.hour + clock.minute) / 1440
    sine, cosine = calendar_pair(phase)
    frame = pd.DataFrame({"sday": sine, "cday": cosine, "weekend": (clock.dayofweek >= 5).astype(int)}, index=clock)
    _lags(frame, raw.Appliances, step, (1, 6, 144, 1008))
    _prior_sensors(frame, raw, {"lights": "light1", "T1": "ktemp1", "RH_1": "krh1", "T6": "out1"}, step)
    return frame, raw.Appliances


def _traffic(raw):
    step = pd.Timedelta(hours=1)
    raw = raw.loc[raw.index.hour.isin((14, 15, 16))].copy()
    raw["temp"] = raw.temp.where(raw.temp > 0)
    by_hour = raw.groupby(level=0, sort=True)
    count = by_hour.traffic_volume.first().where(by_hour.traffic_volume.nunique(dropna=False) == 1)
    clock = count.index[count.index.hour == 16]
    phase = 2 * np.pi * clock.dayofweek / 7
    sine, cosine = calendar_pair(phase)
    frame = pd.DataFrame({"sweek": sine, "cweek": cosine, "weekend": (clock.dayofweek >= 5).astype(int)}, index=clock)
    _annual(frame)
    _lags(frame, count, step, (1, 2, 24, 168))
    weather = {"temp": "temp1", "rain_1h": "rain1", "clouds_all": "cloud1"}
    _prior_sensors(frame, by_hour[list(weather)].median(), weather, step)
    return frame, count.reindex(clock)


def _co2(raw):
    clock = raw.index
    frame = pd.DataFrame({"trend": (clock - pd.Timestamp(_SPLITS["co2"][2])).days // 7}, index=clock)
    _annual(frame)
    _lags(frame, raw.co2, pd.Timedelta(weeks=1), (1, 2, 4, 13, 26, 52, 53))
    return frame, raw.co2


def load_time_task(task: str, cache: Path, *, include_test: bool) -> DomainData:
    """Load finite labels and exact-lag inputs; incomplete origins stay out of every model."""
    if task not in TIME_CARDS or not isinstance(include_test, (bool, np.bool_)):
        raise ValueError("Supply a time-series task and a Boolean include_test")
    spec = TIME_SOURCES[task]
    path = load_pinned_source(Path(cache), spec["file"], spec["url"], spec["sha256"])
    raw = _observations(task, path, include_test)
    frame, y = {"appliances": _appliances, "traffic": _traffic, "co2": _co2}[task](raw)
    frame = frame.loc[frame.notna().all(axis=1) & y.notna(), list(TIME_CARDS[task]["inputs"])]
    first_valid, first_test, anchor, block_days = _SPLITS[task]
    split = np.where(
        frame.index < pd.Timestamp(first_valid),
        "train",
        np.where(frame.index < pd.Timestamp(first_test), "valid", "test"),
    )
    groups = (frame.index.normalize() - pd.Timestamp(anchor)).days.to_numpy(dtype=np.int64) // block_days
    return DomainData(frame, y.loc[frame.index].astype(float).rename("target"), split, groups)
