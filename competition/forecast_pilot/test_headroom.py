"""Check the frozen inputs, feature definitions and treatment of interrupted proposals."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.headroom import RECORDS, _assess, _trace_rows
from competition.forecast_pilot.pilot import read_json
from competition.forecast_pilot.sources import formula


def test_designer_grammar_matches_the_three_frozen_quantities():
    rng = np.random.default_rng(413)
    dates = pd.bdate_range("2016", periods=350)
    inputs = {key: pd.Series(rng.normal(0, 0.02, len(dates)), index=dates) for key in ["r", "market"]}
    inputs["ext"] = pd.Series(rng.uniform(10, 55, len(dates)), index=dates)
    r, market, vix = (inputs[key] for key in ("r", "market", "ext"))
    expected = {
        "market_updated_vix": np.log(vix + 1e-12) * (1 - market),
        "sector_scaled_vix": vix * r.rolling(22).std(ddof=0) / market.rolling(22).std(ddof=0),
        "relative_return_volatility": np.log((r - market).rolling(22).std(ddof=0) + 1e-12),
    }
    proposals = read_json(RECORDS / "protocol.json")["proposals"]
    assert proposals.keys() == expected.keys()
    for key, spec in proposals.items():
        expression = parse_expression(json.dumps(spec["expression"], separators=(",", ":")), True)
        np.testing.assert_allclose(formula(expression, inputs), expected[key], equal_nan=True)
    for raw in ['["div","ext","ext"]', '["mean","r",9]']:
        additions, details = _assess(raw, inputs, None)
        assert not additions and details["status"] == "baseline_fallback" and details["reason"]


def test_roundoff_in_constant_identities_uses_the_baseline():
    identities = [
        ["sub", ["mul", ["div", "r", "market"], "market"], "r"],
        ["abs", ["zscore", "r", 2]],
    ]
    for tree in identities:
        additions, details = _assess(json.dumps(tree), {}, None)
        assert additions == {}
        assert details["status"] == "baseline_fallback"
        assert "unit-scale probe" in details["reason"]


def test_genuinely_varying_small_return_power_is_scored():
    dates = pd.bdate_range("2016", periods=350)
    rng = np.random.default_rng(23)
    inputs = {key: pd.Series(rng.uniform(-0.0005, 0.0005, len(dates)), index=dates) for key in ("r", "market")}
    inputs["ext"] = pd.Series(rng.uniform(10, 40, len(dates)), index=dates)
    squared = ["mul", "r", "r"]
    tree = ["mul", squared, squared]
    additions, details = _assess(json.dumps(tree), inputs, SimpleNamespace(dictionary=pd.DataFrame(index=dates)))
    assert details["status"] == "scored"
    values = additions["generated"]
    assert 0 < values.max() < 1e-12
    np.testing.assert_allclose(values, inputs["r"] ** 4, rtol=1e-12, atol=0)


def test_trace_keeps_completed_proposals_and_excludes_missing_calls():
    path = RECORDS / "requests.json"
    payload = read_json(path)
    model = payload["models"][0]
    tasks = payload["tasks"]
    trace = {k: payload[k] for k in ("experiment", "models", "sampling", "seed", "chat_template_kwargs")}
    trace.update(
        status="interrupted",
        requests_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        model_loads=[{**model, "status": "released"}],
        rows=[],
    )
    for t, ids in zip(tasks[:2], ([7, 1], [8]), strict=True):
        ended = ids[-1] == 1
        trace["rows"].append(
            {
                "model": model["label"],
                "hub_id": model["hub_id"],
                "revision": model["revision"],
                "mode": "hard",
                "task_id": t["id"],
                "seed": 0,
                "messages_sha256": t["messages_sha256"],
                "input_ids": [12],
                "input_tokens": 1,
                "output_ids": ids,
                "output_tokens": len(ids),
                "eos_token_ids": [1],
                "ended_eos": ended,
                "truncated": not ended,
                "finish_reason": "eos" if ended else "time_limit",
                "completion": '"ext"' if ended else '["',
            }
        )
    industries = [t["industry"] for t in tasks]
    assert list(_trace_rows(path, trace, industries)) == ["Aero"]
    trace["status"] = "complete"
    with pytest.raises(ValueError, match="Missing"):
        _trace_rows(path, trace, industries)
    trace["status"] = "interrupted"
    trace["rows"][0]["messages_sha256"] = tasks[-1]["messages_sha256"]
    with pytest.raises(ValueError, match="Unexpected prompt"):
        _trace_rows(path, trace, industries)
