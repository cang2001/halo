"""Pinned EPF benchmark inputs on normalized Belgian delivery slots."""

import csv
import hashlib
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.sources import _snapshot, _write_atomic

FIRST_DAY = "2012-01-09"
_RECORD = "https://zenodo.org/records/4624805"
_FRANCOBELGIAN_HEADER = ("Date", "Prices", "Generation forecast", "System load forecast")
_FILES = {
    "BE.csv": (
        "e05ce0b1d869bff23d81faac4737c623bfeedc65c1965d792c8b509e20c65a20",
        _FRANCOBELGIAN_HEADER,
        {1: "be_price", 2: "fr_generation", 3: "fr_load"},
    ),
    "FR.csv": (
        "ee8b07cbf9204de8a222954936695fb36fb5d344a7ab4a4a9e27d4107d633a5d",
        _FRANCOBELGIAN_HEADER,
        {1: "fr_price"},
    ),
    "DE.csv": (
        "e421cf4eb160cecfec6c7c8222e7168b3c751d0dd6771ba21401784f3f2a4565",
        ("", "Price", "Ampirion Load Forecast", "PV+Wind Forecast"),
        {3: "de_renewables"},
    ),
}
PROVENANCE = {
    "record": _RECORD,
    "files": {name: {"url": f"{_RECORD}/files/{name}", "sha256": info[0]} for name, info in _FILES.items()},
    "paper": "https://arxiv.org/pdf/2008.08004#page=7",
    "license_record": "https://zenodo.org/api/records/4624805",
    "rights": "Zenodo lists other-open. The benchmark authors attribute the original data to third-party owners.",
    "time": (
        "The authors use local delivery dates with 24 slots, averaging the repeated hour and interpolating the "
        "missing hour. D−1 availability of forecast profiles follows the benchmark. The CSVs omit issue timestamps."
    ),
    "units": {
        "be_price": "Belgian EPEX day-ahead clearing price in EUR/MWh. Lag this target when using it as a predictor.",
        "fr_price": "French EPEX day-ahead clearing price in EUR/MWh. Use a previous auction at the forecast origin.",
        "fr_load": "French RTE day-ahead system load forecast, MW",
        "fr_generation": "French RTE day-ahead generation forecast, MW",
        "de_renewables": "Wind plus solar generation forecast for delivery day in the Amprion, TenneT and 50Hertz zones, MW",
    },
}


def fetch_sources(cache: Path) -> dict[str, Path]:
    """Fetch the three benchmark files or verify the cached copies against their pinned SHA-256."""
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Place the public benchmark cache outside the checkout")
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (expected, _, _) in _FILES.items():
        path = cache / name
        cached = path.exists()
        raw = path.read_bytes() if cached else _snapshot(f"{_RECORD}/files/{name}", cache)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Benchmark source SHA-256 mismatch for {name}")
        if not cached:
            _write_atomic(path, raw)
        paths[name] = path
    return paths


def _read_slots(path: Path, slots: pd.DatetimeIndex) -> pd.DataFrame:
    _, header, columns = _FILES[path.name]
    first = slots[0].strftime("%Y-%m-%d").encode()
    last = slots[-1].strftime("%Y-%m-%d").encode()
    window = BytesIO()
    with path.open("rb") as stream:
        actual_header = tuple(next(csv.reader([stream.readline().decode("utf-8-sig")], skipinitialspace=True)))
        if actual_header != header:
            raise ValueError(f"Unexpected benchmark header for {path.name}")
        for row in stream:
            # Bound by the date prefix before the CSV parser can inspect any later value.
            day = row[:10]
            if day > last:
                break
            if day >= first:
                window.write(row)
    if not window.tell():
        raise ValueError(f"Missing delivery slots in {path.name}")
    window.seek(0)
    frame = pd.read_csv(window, header=None, usecols=[0, *columns], dtype=dict.fromkeys(columns, float))
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop(0), format="%Y-%m-%d %H:%M:%S"), name=slots.name)
    if not frame.index.equals(slots):
        raise ValueError(f"Expected every normalized hourly delivery slot exactly once in order in {path.name}")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Nonfinite value in the selected columns of {path.name}")
    return frame.rename(columns=columns)


def load_panel(cache: Path, *, end: str = "2013-12-31") -> pd.DataFrame:
    """Load native delivery slots through an inclusive ISO date. Lag price predictors and use issued day-D forecasts on D."""
    if not isinstance(end, str) or date.fromisoformat(end).isoformat() != end or not FIRST_DAY <= end <= "2016-12-31":
        raise ValueError(f"Supply an ISO date from {FIRST_DAY} through 2016-12-31")
    end_hour = pd.Timestamp(end) + pd.Timedelta(hours=23)
    slots = pd.date_range(FIRST_DAY, end_hour, freq="h", name="delivery_time")
    paths = fetch_sources(cache)
    panel = pd.concat([_read_slots(path, slots) for path in paths.values()], axis=1)
    return panel.loc[:, ["be_price", "fr_price", "fr_load", "fr_generation", "de_renewables"]]
