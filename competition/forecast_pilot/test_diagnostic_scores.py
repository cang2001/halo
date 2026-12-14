"""Exercise paired scoring and mathematical equivalence on synthetic inputs and fixture traces."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import diagnostic_scores as scoring
from competition.forecast_pilot.diagnostic_requests import build_requests

VIX = {"symbol": "VIX", "title": "Fixture VIX", "url": "https://example.test/vix.csv"}
EXPRESSIONS = {
    "relative_magnitude": ["mean", ["abs", ["sub", "r", "market"]], 5],
    "past_dispersion": ["lag", ["std", ["sub", "r", "market"], 10], 2],
    "external_change": ["sub", ["logabs", "ext"], ["logabs", ["lag", "ext", 5]]],
    "standardized_spread": ["sub", ["zscore", "r", 5], ["lag", ["zscore", "market", 22], 2]],
}


def test_equivalence_accepts_rewrites_and_detects_wrong_dates_signs_and_masks():
    paths = scoring._paths()
    reference = "mean(abs(r-market),5)"
    assert scoring._intent("mean(abs(market-r),5)", reference, paths)[0]
    assert not scoring._intent("mean(abs(market-r),10)", reference, paths)[0]
    assert not scoring._intent("logabs(lag(ext,5))-logabs(ext)", "logabs(ext)-logabs(lag(ext,5))", paths)[0]
    matches, diagnostics = scoring._intent("r+(lag(market,2)-lag(market,2))", "r", paths)
    assert not matches and all(p["different_finite_mask"] for p in diagnostics.values())
    with pytest.raises(ValueError, match="degenerate"):
        scoring._intent("r-r", "r-r", paths)


def _fixture_trace(requests, digest):
    trace = {
        "experiment": scoring.EXPERIMENT,
        "requests_sha256": digest,
        "models": requests["models"],
        "status": "interrupted",
        "dtype": "torch.bfloat16",
        "preflight": {
            "dtype": "torch.bfloat16",
            "cpu_native_bf16": True,
            "mkldnn_available": True,
            "mkldnn_enabled": True,
        },
        "device": "cpu",
        "require_bf16": True,
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 0,
        "sampling": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": 80},
        "model_loads": [{**m, "status": "released"} for m in requests["models"]],
        "rows": [],
    }
    models = {m["label"]: m for m in requests["models"]}
    tasks = {t["id"]: t for t in requests["tasks"]}
    for cell in requests["order"][:-1]:
        label, task_id, mode = (cell[k] for k in ("model", "task_id", "mode"))
        task, model = tasks[task_id], models[label]
        if task["kind"] == "translation":
            expr = "r" if label == "april4b" and mode == "free" else EXPRESSIONS[task_id]
            text = json.dumps(expr)
        elif task["has_external"]:
            text = '"ext"' if mode == "hard" else '["add","r",["sub","ext","ext"]]'
        else:
            text = '"r"' if mode == "hard" else "unparseable"
        cap = (label, task_id, mode) == ("april4b", "relative_magnitude", "free")
        tokens = [23] * 80 if cap else [23, 4]
        trace["rows"].append(
            {
                **cell,
                "hub_id": model["hub_id"],
                "revision": model["revision"],
                "seed": 0,
                "messages_sha256": scoring._message_digest(task["messages"]),
                "input_tokens": 2,
                "input_ids": [7, 9],
                "eos_token_ids": [4],
                "output_ids": tokens,
                "output_tokens": len(tokens),
                "ended_eos": not cap,
                "truncated": cap,
                "finish_reason": "length" if cap else "eos",
                "completion": text,
            }
        )
    return trace


def test_trace_guard_rejects_changed_prompt_tokens_termination_and_false_completeness():
    requests = build_requests({"Food": {}, "Trans": {}}, VIX)
    trace = _fixture_trace(requests, "digest")
    scoring._verified_rows(requests, trace, "digest")
    for flag in ("cpu_native_bf16", "mkldnn_available", "mkldnn_enabled"):
        altered = deepcopy(trace)
        altered["preflight"][flag] = False
        with pytest.raises(ValueError, match="preflight"):
            scoring._verified_rows(requests, altered, "digest")
    for key, value in [
        ("input_ids", [9, 7]),
        ("messages_sha256", "different"),
        ("ended_eos", True),
        ("hub_id", "wrong"),
    ]:
        altered = deepcopy(trace)
        altered["rows"][0][key] = value
        with pytest.raises(ValueError):
            scoring._verified_rows(requests, altered, "digest")
    trace["status"] = "complete"
    with pytest.raises(ValueError, match="omitted"):
        scoring._verified_rows(requests, trace, "digest")


def test_crossed_scorecard_keeps_invalid_fallback_missing_and_fixed_vix_control_separate(tmp_path, monkeypatch):
    dates = pd.bdate_range("2009-01-01", "2024-02-01")
    rng = np.random.default_rng(117)
    panel = pd.DataFrame(rng.normal(0, 0.015, (len(dates), 2)), index=dates, columns=["Food", "Trans"])
    panel.loc["2024":] = np.inf
    limited = panel.loc[: scoring.DEVELOPMENT_END]
    found_dates = scoring.ForecastEvaluator(limited, "Food").evaluate({})["n_eval"]
    monkeypatch.setattr(scoring, "EXPECTED_DATES", found_dates)
    monkeypatch.setattr(scoring, "load_returns", lambda cache: panel)
    monkeypatch.setattr(scoring, "load_catalog", lambda cache: [VIX])

    def external(record, cache, index):
        assert index[-1].year == 2023
        return pd.Series(
            22 + 0.01 * np.arange(len(index)) + np.sin(np.arange(len(index)) / 9), index=index, name="VIX"
        )

    monkeypatch.setattr(scoring, "load_external", external)
    monkeypatch.setattr(scoring, "record_sources", lambda *args, **kwargs: None)
    requests = build_requests({"Food": {}, "Trans": {}}, VIX)
    scoring.write_json(tmp_path / "requests.json", requests)
    digest = hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest()
    scoring.write_json(tmp_path / "generations.json", _fixture_trace(requests, digest))

    report = scoring.score_diagnostic(tmp_path, tmp_path)
    assert report == scoring.read_json(tmp_path / "scorecard.json")
    assert len(report["rows"]) == 48
    assert report["groups"]["april4b/free/translation"]["numerically_correct"] == 0
    assert report["groups"]["april4b/hard/translation"]["numerically_correct"] == 4
    assert report["groups"]["april4b/free/translation"]["truncated"] == 1
    assert report["groups"]["april4b/free/translation"]["grammar_valid"] == 4
    assert report["april_size_pairs"]["free"]["mean_right_minus_left"]["translation"] == 1
    assert report["format_pairs"]["april8b"]["mean_right_minus_left"]["translation"] == 0
    forecast = {(r["model"], r["task_id"], r["mode"]): r for r in report["rows"] if r["kind"] == "forecast"}
    invalid = forecast["april4b", "food-raw", "free"]
    assert invalid["status"] == "invalid" and invalid["score"]["gain"] == 0
    assert invalid["score"]["n_eval"] == found_dates and "compact_one" in invalid["gain_vs_control"]
    assert forecast["april4b", "food-vix", "hard"]["gain_vs_control"]["vix_level"] == pytest.approx(0)
    assert forecast["april4b", "food-vix", "free"]["numeric_external_use"] is False
    assert forecast["april4b", "food-vix", "hard"]["numeric_external_use"] is True
    closest = forecast["april4b", "food-raw", "hard"]["closest_dictionary"]
    assert closest["name"] == "mean_return_1" and closest["signed_correlation"] == pytest.approx(1)
    missing = report["rows"][-1]
    assert missing["status"] == "missing" and missing["grammar_valid"] is None
