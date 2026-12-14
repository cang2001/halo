"""Load ten feature-design tasks and keep grouped outcomes sealed during validation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.domain_data import DomainData, calendar_pair
from competition.forecast_pilot.sources import load_pinned_source
from competition.forecast_pilot.suite_static import SOURCES, STATIC_CARDS
from competition.forecast_pilot.suite_timeseries import TIME_CARDS, load_time_task

CARDS = {**STATIC_CARDS, **TIME_CARDS}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _inputs(task, rows):
    if task == "auto":
        frame = rows.iloc[:, 1:7].copy()
        frame["europe"], frame["japan"] = rows.origin.eq("2"), rows.origin.eq("3")
    elif task == "abalone":
        frame = rows.iloc[:, 1:8].copy()
        frame["female"], frame["infant"] = rows.Sex.eq("F"), rows.Sex.eq("I")
    elif task == "building":
        frame = rows[["X1", "X2", "X3", "X4", "X5", "X7"]].copy()
        for i in (3, 4, 5):
            frame[f"orient{i}"] = pd.to_numeric(rows.X6).eq(i)
        for i in range(1, 6):
            frame[f"dist{i}"] = pd.to_numeric(rows.X8).eq(i)
    elif task == "forest":
        month = rows.month.map({s: i for i, s in enumerate(_MONTHS)})
        if month.isna().any() or not rows.day.isin(["mon", "tue", "wed", "thu", "fri", "sat", "sun"]).all():
            raise ValueError("Invalid fire calendar label")
        angle = 2 * np.pi * month / 12
        frame = rows.iloc[:, :2].copy()
        frame["month_sin"], frame["month_cos"] = calendar_pair(angle)
        frame["weekend"] = rows.day.isin(["sat", "sun"])
        frame = pd.concat([frame, rows.iloc[:, 4:-1]], axis=1)
    else:
        frame = rows.iloc[:, :-1].copy()
    frame.columns = list(STATIC_CARDS[task]["inputs"])
    if task == "auto":
        frame["hp"] = frame.hp.replace({"?": np.nan, "": np.nan, "NaN": np.nan})
    frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(frame.to_numpy()).any() or frame.drop(columns=["hp"] if task == "auto" else []).isna().any().any():
        raise ValueError(f"Unadmitted nonfinite input in {task}")
    return frame


def _grouped(task, path, include_test):
    spec = SOURCES[task]
    if task == "yacht":
        rows = pd.read_csv(path, sep=r"\s+", names=spec.headers, dtype=str, keep_default_na=False)
    else:
        rows = pd.read_csv(path, sep=";" if task == "wine" else ",", dtype=str, keep_default_na=False)
    if tuple(rows) != spec.headers:
        raise ValueError(f"Unexpected source columns for {task}")
    frame = _inputs(task, rows)
    if task == "auto":
        identifiers = [name.lower().split() for name in rows.car_name]
    else:
        group_columns = {"forest": ["x", "y"], "building": list(frame)[:5], "yacht": list(frame)[:5]}
        values = frame[group_columns.get(task, list(frame))]
        identifiers = (list(row) for row in values.itertuples(index=False, name=None))
    groups = np.array(
        [
            hashlib.sha256(json.dumps([task, key], separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            for key in identifiers
        ]
    )
    ordered = sorted(set(groups))
    a, b = len(ordered) * 3 // 5, len(ordered) * 4 // 5
    labels = {group: "train" if i < a else "valid" if i < b else "test" for i, group in enumerate(ordered)}
    split = np.array([labels[g] for g in groups])
    admitted = (split != "test") | include_test
    if task == "yacht":
        # A header check exposed one outcome from the first hull before scoring. Quarantine its entire series.
        admitted &= groups != groups[0]
    target_column = "Y1" if task == "building" else spec.headers[-1]
    target = pd.to_numeric(rows.loc[admitted, target_column], errors="raise").astype(float)
    if not np.isfinite(target).all() or (task == "forest" and (target < 0).any()):
        raise ValueError(f"Invalid admitted target in {task}")
    target = np.log1p(target).round(12) if task == "forest" else target
    return DomainData(frame.loc[admitted], target.rename("target"), split[admitted], groups[admitted])


def load_suite(task, cache, *, include_test):
    """Return ordered numeric inputs and targets for the explicitly requested partitions."""
    if not isinstance(include_test, bool):
        raise ValueError("Specify include_test as a Boolean.")
    if task in TIME_CARDS:
        return load_time_task(task, Path(cache), include_test=include_test)
    if task not in SOURCES:
        raise ValueError(f"Unknown suite task {task!r}")
    spec = SOURCES[task]
    path = load_pinned_source(Path(cache), spec.file, spec.download, spec.sha256)
    return _grouped(task, path, include_test)
