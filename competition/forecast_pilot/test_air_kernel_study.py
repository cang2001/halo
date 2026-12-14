"""Forecast-origin, selection, and paired-scoring regressions for the kernel pilot."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import air_kernel_study as study


def sample():
    dates = pd.date_range("2013-03-01", periods=220, name="delivery_day")
    rng = np.random.default_rng(101)
    frame = pd.DataFrame(rng.normal(size=(len(dates), len(study.INPUTS))), index=dates, columns=study.INPUTS)
    frame["target"] = 4 * np.exp(-(frame.pm**2)) + rng.normal(0, 0.1, len(frame))
    frame.loc[dates[::11], "target"] = np.nan
    frame.loc[dates[::7], "pm"] = np.nan
    return frame


def test_station_freeze_matches_validation_and_ignores_future():
    frame = sample()
    origin, stop = "2013-08-01", "2013-10-01"
    raw = study.raw_features(frame)
    assert raw.shape[1] == 44
    pd.testing.assert_series_equal(raw.pm_d7, frame.pm.shift(6), check_names=False)
    features = [["kernel", ["rbf", ["pm", ["fir", "wind", [0.6, 0.4]]], 0.8], 50]]
    with threadpool_limits(limits=1):
        pred, dates, _ = study.fit_station(frame, raw, features, origin, stop, [0.03])
        state = study.fit_station(frame, raw, features, origin, origin, [0.03], freeze=True)
        changed = frame.copy()
        changed.loc[origin:, ["pm", "target"]] = 1e6
        state_changed = study.fit_station(
            changed, study.raw_features(changed), features, origin, origin, [0.03], freeze=True
        )
        assert state_changed == state
        applied = study.predict_locked(frame, raw, json.loads(json.dumps(state)))
    assert state["n_train"] == study.train_rows(frame, origin).sum()
    assert frame.loc[dates, "target"].notna().all()
    np.testing.assert_allclose(pred[:, 0], applied[dates], atol=1e-11)


def test_greedy_search_budget_and_ordered_ties():
    catalog = {str(i): ["value", str(i)] for i in range(24)}
    calls = []

    def evaluate(specs):
        calls.append(specs)
        return {"mse": 1.0}

    chosen, rounds = study.greedy_catalog(catalog, evaluate)
    assert chosen == ["0", "1", "2"]
    assert [len(r) for r in rounds] == [24, 23, 22] and len(calls) == 69
    assert all(len({spec[1] for spec in attempt}) == len(attempt) for attempt in calls)


def test_invalid_attempts_and_exact_ties():
    banks = {"s": {"validation": {"mse": 1.0}}, "r": {"validation": {"mse": 0.5}}}
    methods = {
        "s1": {"bank": "s", "valid": True},
        "s2": {"bank": "s", "valid": True},
        "bad": {"bank": "r", "valid": False},
    }
    assert study.choose_winner(["bad", "s2", "s1"], methods, banks) == "s2"
    assert study.choose_winner(["bad"], methods, banks) == "raw"


def test_paired_gain_uses_shared_missing_mask_and_keeps_calendar_days():
    ix = pd.date_range("2016-03-01", periods=365)
    reference = pd.DataFrame({"a": 1.0, "b": 3.0}, index=ix)
    reference.iloc[156:159] = np.nan
    reference.iloc[23:201, 1] = np.nan
    candidate = reference.copy()
    candidate.a *= 0.4
    result = study.paired_comparison(candidate, reference)
    assert result["gain"] == pytest.approx(1 - candidate.sum().sum() / reference.sum().sum())
    assert result["n_dates"] == 365 and result["by_station"]["a"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="masks"):
        study.paired_comparison(candidate.fillna(0), reference)


def test_corrupt_lock_rejected_before_reading_any_holdout(tmp_path):
    locked = tmp_path / "lock.json.gz"
    study.write_json(locked, {"sha256": "wrong", "payload": {"schema": "beijing_kernel_lasso_v1"}})
    with patch.object(study, "load_air", side_effect=AssertionError), pytest.raises(ValueError, match="Frozen fit"):
        study.score_study(tmp_path, locked, tmp_path)


def test_incomplete_generation_cannot_select_winners(tmp_path):
    requests = tmp_path / "requests.json"
    trace = tmp_path / "trace.json"
    study.write_json(requests, {"tasks": [{"id": "one", "kind": "forecast"}, {"id": "two", "kind": "forecast"}]})
    study.write_json(trace, {"status": "complete", "attempts": [{"id": "one"}], "rows": [{"id": "one"}]})
    with patch.object(study, "load_air", side_effect=AssertionError), pytest.raises(ValueError, match="first-attempt"):
        study.design_study(tmp_path, requests, trace, tmp_path)


def test_forecast_digest_independent_of_completed_format_controls():
    tasks = {"tasks": [{"id": "forecast-one", "kind": "forecast"}, {"id": "format-one", "kind": "format"}]}
    trace = {
        "attempts": [{"id": "forecast-one"}],
        "rows": [{"id": "forecast-one", "text": "answer"}],
        "preflight": {"model": "fixed"},
        "requests_sha256": "requests",
    }
    early = study.forecast_trace_digest(tasks, trace)
    trace["attempts"].append({"id": "format-one"})
    trace["rows"].append({"id": "format-one"})
    assert study.forecast_trace_digest(tasks, trace) == early
    trace["rows"][0]["text"] = "different answer"
    assert study.forecast_trace_digest(tasks, trace) != early


def test_literal_selector_only_recovers_identical_known_id_pairs():
    catalog = study.read_json(study.HERE / "catalog.json")
    ids = ["pm_memory", "wind_change", "pm_rain"]

    def decode(features):
        return study.literal_selection(
            {"outer_shape": True}, json.dumps({"version": 2, "features": features}), catalog
        )

    assert decode([[ids[0], ids[0]], ["ref", ids[1]], [ids[2], ids[2]]]) == ([catalog[x] for x in ids], True)
    assert decode([[ids[0], ids[1]], ["ref", ids[1]], [ids[2], ids[2]]]) == ([], False)
    assert decode([[ids[0], ids[0]], ["missing", "missing"], [ids[2], ids[2]]]) == ([], False)
    assert decode([[ids[0], ids[0]], ["ref", ids[0]], [ids[2], ids[2]]]) == ([], False)
    assert study.literal_selection({"outer_shape": False}, "", catalog) == ([], False)


def test_numeric_novelty_distinguishes_copied_and_new_coordinates():
    frame = sample()
    raw = study.raw_features(frame)
    original = ["kernel", ["rbf", ["pm"], 0.5], 50]
    new = ["value", ["mul", "temp", "no2"]]
    with threadpool_limits(limits=1):

        def fit(specs):
            return study.fit_station(frame, raw, specs, study.TEST_START, study.TEST_START, [0.03], freeze=True)

        copied, outside = study.span_residuals(frame, raw, fit([original]), fit([original, new]))
    assert copied < 1e-20 and outside > 0.1
