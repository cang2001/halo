"""Check how the pilot scores duplicate, malformed, and missing proposals."""

import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import pilot
from competition.forecast_pilot.pilot import (
    near_equivalents,
    parse_features,
    record_sources,
    replay_with_more_starting_features,
    summarize,
)
from competition.forecast_pilot.sources import CBOE_CATALOG_URL, FRENCH_URL


def test_unambiguous_fenced_json_and_feature_budget():
    feature = {"name": "recent_move", "formula": "r - lag(r,5)", "rationale": "Change in the daily return"}
    content = json.dumps({"features": [feature]})
    assert parse_features("```json\n" + content + "\n```") == [feature]
    with pytest.raises(ValueError):
        parse_features(json.dumps({"features": [feature, feature]}))
    with pytest.raises(ValueError):
        parse_features("I propose " + content)


def test_near_duplicate_detection_does_not_use_development_values():
    dates = pd.bdate_range("2020-01-01", "2022-12-31")
    x = pd.Series(np.sin(np.arange(len(dates)) / 10), index=dates)
    transformed = -2 * x + 1
    transformed.loc["2021":] = x.loc["2021":].abs()
    assert near_equivalents(transformed, {"dictionary": x}) == ["dictionary"]


def test_frozen_replay_accepts_appended_dates_but_rejects_changed_histories(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "report"
    (cache / "sources").mkdir(parents=True)
    out.mkdir()
    archive = cache / "sources" / (hashlib.sha256(FRENCH_URL.encode()).hexdigest() + ".json")
    archive.write_text(json.dumps({"url": FRENCH_URL, "sha256": "updated archive"}))
    frozen = [
        {"url": FRENCH_URL, "sha256": "old archive", "effective_sha256": "same history"},
        {"url": CBOE_CATALOG_URL, "sha256": "original catalog", "effective_sha256": "same records"},
    ]
    receipts = out / "source_receipts.json"
    receipts.write_text(json.dumps(frozen))
    inputs = {FRENCH_URL: "same history", CBOE_CATALOG_URL: "same records"}
    record_sources(cache, out, inputs, verify_existing=True)
    assert {r["sha256"] for r in json.loads(receipts.read_text())} == {"original catalog", "updated archive"}
    inputs[FRENCH_URL] = "revised history"
    with pytest.raises(ValueError, match="differ"):
        record_sources(cache, out, inputs, verify_existing=True)


def test_invalid_formula_keeps_baseline_score_and_separate_source_controls(tmp_path, monkeypatch):
    dates = pd.date_range("2018-01-01", periods=8)
    returns = pd.DataFrame({"Oil": range(8), "Banks": range(8)}, index=dates)
    external = returns["Oil"] + 10
    source = {"symbol": "OVX", "url": "https://example.org/ovx.csv", "title": "Oil volatility"}
    task = {"id": "oil-web-31", "industry": "Oil", "arm": "web", "seed": 31}
    pilot.write_json(tmp_path / "requests.json", {"tasks": [task], "catalog": [source]})
    digest = hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest()
    trace = {
        **task,
        "source_symbol": "OVX",
        "source_record": source,
        "turns": [{"kind": "features"}],
        "completion": "?",
    }
    pilot.write_json(tmp_path / "generations.json", {"requests_sha256": digest, "tasks": [trace]})
    evaluator = Mock()
    evaluator.dictionary = {"market_log_rv_5": external, "downside_log_rv_22": external}
    evaluator.evaluate.side_effect = lambda additions: {"columns": list(additions)}
    monkeypatch.setattr(pilot, "load_returns", lambda cache: returns)
    monkeypatch.setattr(pilot, "load_external", lambda source, cache, index: external)
    monkeypatch.setattr(pilot, "ForecastEvaluator", lambda panel, industry: evaluator)
    monkeypatch.setattr(pilot, "record_sources", Mock())

    pilot.score_run(tmp_path, tmp_path, tmp_path / "generations.json")
    result = pilot.read_json(tmp_path / "scorecard.json")
    row = result["proposals"][0]
    assert row["status"] == "invalid" and "score" not in row
    assert result["summary"]["Oil/web"]["mean_development_gain"] == 0
    controls = result["same_source_controls"]
    assert controls[row["source_controls"]["1"]]["columns"] == ["external_level"]
    assert controls[row["source_controls"]["2"]]["columns"] == ["external_level", "external_change_5"]


def test_replay_uses_expanded_start_as_its_denominator_and_retains_same_named_proposal():
    evaluator = Mock()
    evaluator.evaluate.return_value = {"mse": 0.75, "validation_mse": 0.4, "n_eval": 100}
    starting = {"market_log_rv_5": 1}
    score = replay_with_more_starting_features(
        evaluator, starting, {"mse": 1.5, "validation_mse": 0.5}, {"market_log_rv_5": 2}
    )
    evaluator.evaluate.assert_called_once_with({"market_log_rv_5": 1, "generated/market_log_rv_5": 2})
    assert score["gain"] == 0.5
    assert score["validation_gain"] == pytest.approx(0.2)


def test_invalid_answer_defaults_to_baseline_and_missing_calls_stay_missing():
    rows = [
        {
            "id": "a",
            "industry": "Oil",
            "arm": "raw",
            "status": "scored",
            "features": [],
            "score": {"gain": 0.02, "validation_gain": 0.005},
            "low_contribution_count": 1,
        },
        {"id": "b", "industry": "Oil", "arm": "raw", "status": "invalid"},
        {"id": "c", "industry": "Oil", "arm": "web", "status": "missing"},
    ]
    summary = summarize(rows)
    assert summary["Oil/raw"]["mean_development_gain"] == 0.01
    assert summary["Oil/raw"]["reward_selections"][0]["selected_on_validation"] == "a"
    assert summary["Oil/raw"]["reward_selections"][-1]["selected_on_validation"] == "baseline"
    assert summary["Oil/web"]["mean_development_gain"] is None
    assert summary["Oil/web"]["reward_selections"] == []
