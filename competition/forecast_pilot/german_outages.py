"""Historical German EEX event counts known before the day-ahead auction."""

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow.dataset as ds

from competition.forecast_pilot.sources import _write_atomic

_FILENAME = "outages_2015-2024_clean.parquet"
_SIZE = 78_094_303
_URL = f"https://zenodo.org/records/15204429/files/{_FILENAME}?download=1"
_SHA256 = "685f3455e49fc6b10602f1020aee45f2cce6b32638239590d257ac3ecfd49860"
_IDS = "Event_eex_real_time"
OUTAGE_CARD = (
    "ext counts distinct reported German generation outages active at 10:00 Europe/Berlin on the day "
    "before delivery, two hours before the auction and the same for all 24 delivery slots."
)
OUTAGE_PROVENANCE = {
    "source": "Chiara Fusar Bassini, Time series of available capacity of German power generation units (2015–2024)",
    "doi": "https://doi.org/10.5281/zenodo.15204429",
    "url": _URL,
    "sha256": _SHA256,
    "publisher_md5": "56c01e9fa02671588734ce8b4875cdfe",
    "bytes": _SIZE,
    "license": "CC BY 4.0",
    "columns": ["DateTime", _IDS],
    "units": "Distinct EEX generation outage event IDs across reporting units, planned and unplanned",
    "cutoff": "D−1 10:00 Europe/Berlin for every EPF wall-clock slot on D, before the D−1 12:00 auction.",
    "reconstruction": (
        "The archive selects changes published before its observation hour and includes active events "
        "whose reported interval contains that hour. Count the union of semicolon-delimited IDs."
    ),
    "limits": (
        "Historical outage activity at the prior morning's cutoff. The public Parquet lacks a full message "
        "timeline for projecting planned MW at tomorrow's delivery hours. Its capacity columns use "
        "retrospective generation corrections and are excluded."
    ),
    "method_url": "https://github.com/chiara-fb/avail-time-series/blob/main/iterate.py",
    "cleaning_url": "https://github.com/chiara-fb/avail-time-series/blob/main/transform.py",
}


def _archive(cache: Path) -> Path:
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Place the outage archive outside the checkout")
    path = cache / _FILENAME
    if path.is_file():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != _SHA256:
                raise ValueError("Cached outage archive SHA-256 differs from the frozen source")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        request = Request(_URL, headers={"User-Agent": "Halo-forecast-pilot/1.0"})
        with urlopen(request, timeout=120) as response:
            data = response.read(_SIZE + 1)
        if len(data) != _SIZE or hashlib.sha256(data).hexdigest() != _SHA256:
            raise ValueError("Downloaded outage archive differs from the frozen source")
        _write_atomic(path, data)
    return path


def load_outage_feature(cache: Path, slots: pd.DatetimeIndex) -> pd.Series:
    """Return the prior-morning event count on each timezone-naive EPF delivery slot."""
    if slots.tz is not None or slots.hasnans:
        raise ValueError("Supply nonmissing EPF local wall-clock delivery slots without a timezone")
    if slots.empty:
        return pd.Series(index=slots, dtype="int64", name="outages")
    # Localize only the observation hour: EPF uses 24 synthetic slots even on clock-change days.
    prior = slots.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=10)
    observations = prior.tz_localize("Europe/Berlin").tz_convert("UTC").tz_localize(None)
    requested = observations.unique()
    hour = ds.field("DateTime")
    selector = (hour >= requested.min()) & (hour <= requested.max()) & hour.isin(requested)
    rows = ds.dataset(_archive(cache), format="parquet").to_table(columns=["DateTime", _IDS], filter=selector)
    frame = rows.to_pandas(ignore_metadata=True).dropna(subset=[_IDS])
    # Empty strings represent an observed unit with no active event. A completely missing hour is unknown.
    counts = pd.Series(0, index=pd.DatetimeIndex(frame["DateTime"].unique()), dtype="int64")
    missing = requested.difference(counts.index)
    if len(missing):
        raise ValueError(f"No EEX observation at {missing[0]} UTC for {len(missing)} requested dates")
    entries = frame.loc[frame[_IDS].ne(""), ["DateTime", _IDS]].copy()
    entries[_IDS] = entries[_IDS].str.split(";")
    entries = entries.explode(_IDS)
    entries[_IDS] = entries[_IDS].str.strip()
    active = entries.loc[entries[_IDS].ne("")].groupby("DateTime")[_IDS].nunique()
    counts.loc[active.index] = active
    return counts.reindex(observations).set_axis(slots).rename("outages")
