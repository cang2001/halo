"""Check the paired source, turn, slot and forecast accounting for selective repairs."""

import hashlib
import json
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import selective_scores as scoring
from competition.forecast_pilot.selective_repair import apply_repairs, repair_plan


def _trace(requests, digest):
    return {
        **scoring.HEADER,
        "experiment": scoring.SELECTIVE_EXPERIMENT,
        "requests_sha256": digest,
        "reference_requests_sha256": requests["reference_requests_sha256"],
        "reference_generations_sha256": requests["reference_generations_sha256"],
        "require_bf16": True,
        "dtype": "torch.bfloat16",
        "sampling": scoring.SAMPLING,
        "preflight": {
            "dtype": "torch.bfloat16",
            "cpu_native_bf16": True,
            "mkldnn_enabled": True,
            "mkldnn_available": True,
        },
        "status": "interrupted",
        "tasks": [],
    }


def _response(task, completion):
    return {
        **{k: task[k] for k in (*scoring.IDENTITY, "source_symbol")},
        "turns": [
            {
                "kind": "selective_repair",
                "call_id": task["id"] + "/selective_repair",
                "seed": task["seed"] + 1,
                "messages": [
                    *task["initial_messages"],
                    {"role": "assistant", "content": task["initial_completion"]},
                    {"role": "user", "content": task["repair_feedback"]},
                ],
                "sampling": scoring.SAMPLING,
                "completion": completion,
                "output_tokens": 1,
                "output_token_ids": [42],
            }
        ],
    }


def _draft(interface):
    return json.dumps(
        {
            "features": [
                {
                    "name": "amplitude",
                    "formula": "abs(r)" if interface == "infix" else ["abs", "r"],
                    "rationale": "Return magnitude",
                },
                {"name": "context", "formula": "unknown", "rationale": "Context for the return"},
            ]
        }
    )


def test_new_trace_must_be_the_exact_single_new_call_for_the_archived_draft():
    task = {
        "id": "i",
        "industry": "Chips",
        "arm": "raw",
        "interface": "infix",
        "seed": 31,
        "source_symbol": None,
        "initial_messages": [{"role": "user", "content": "original"}],
        "initial_completion": _draft("infix"),
        "repair_feedback": "diagnostic",
    }
    requests = {
        "tasks": [task],
        "reference_requests_sha256": "archived requests",
        "reference_generations_sha256": "archived output",
    }
    trace = _trace(requests, "new requests")
    trace["tasks"] = [_response(task, "?")]
    assert scoring._verified_replies(requests, trace, "new requests")["i"]["completion"] == "?"
    for choose, key, value in [
        ("header", "reference_generations_sha256", "wrong"),
        ("header", "require_bf16", False),
        ("turn", "messages", []),
        ("turn", "seed", 31),
        ("turn", "kind", "repair"),
        ("row", "source_symbol", "VIX"),
    ]:
        altered = deepcopy(trace)
        targets = {"header": altered, "row": altered["tasks"][0], "turn": altered["tasks"][0]["turns"][0]}
        targets[choose][key] = value
        with pytest.raises(ValueError):
            scoring._verified_replies(requests, altered, "new requests")


def test_locked_rows_are_checked_against_the_archived_metadata():
    plan = repair_plan(_draft("infix"), "infix", False)
    merged = apply_repairs(plan, '{"repairs":[{"slot":2,"formula":"market"}]}', "infix", False)
    merged["slots"][0]["final"]["rationale"] = "changed"
    with pytest.raises(ValueError, match="locked slot"):
        scoring._row_comparison(plan, merged, None)


def test_missing_call_partial_strict_and_original_policies_use_paired_forecast_dates(tmp_path, monkeypatch):
    ref, out = tmp_path / "reference", tmp_path / "scored"
    dates = pd.bdate_range("2009-01-01", "2024-02-01")
    rng = np.random.default_rng(238)
    panel = pd.DataFrame(rng.normal(0, 0.012, (len(dates), 2)), columns=["Chips", "Rtail"], index=dates)
    panel.loc["2024":] = np.inf
    limited = panel.loc[: scoring.DEVELOPMENT_END]
    ext = pd.Series(np.exp(rng.normal(3, 0.15, len(limited))), index=limited.index, name="SX")
    source = {"symbol": "SX", "title": "Fixture index", "url": "https://example.test/sample.csv"}
    catalog = [source]
    ev = scoring.ForecastEvaluator(limited, "Chips")
    baseline = ev.baselines()
    fp = scoring.ForecastEvaluator(limited, "Rtail")
    baselines = {"Chips": baseline, "Rtail": fp.baselines()}
    old_trace, old_rows, tasks = [], [], []
    for industry, arm, interface in product(("Chips", "Rtail"), ("raw", "web"), ("infix", "typed")):
        seed = 31 if (industry == "Chips") == (arm == "raw") else 47
        task = {
            "id": f"{industry}-{arm}-{interface}",
            "industry": industry,
            "arm": arm,
            "interface": interface,
            "seed": seed,
            "source_symbol": "SX" if arm == "web" else None,
            "initial_messages": [{"role": "user", "content": "fixture"}],
            "initial_completion": _draft(interface),
        }
        task["repair_feedback"] = repair_plan(task["initial_completion"], interface, arm == "web")["feedback"]
        old_trace.append(
            {
                "id": task["id"],
                "turns": [{"kind": "repair", "call_id": task["id"] + "/repair", "completion": _draft(interface)}],
            }
        )
        old_rows.append(
            {
                **{k: task[k] for k in scoring.IDENTITY},
                "source_record": source if arm == "web" else None,
                "source_controls": {},
                "first_probe_valid": False,
                "final_probe_valid": False,
                "final_real_valid": False,
                "status": "invalid",
                "score": baselines[industry]["baseline"],
                "features": [],
                "expanded_start": None,
                "relative_mse_gain_vs_comparator": {},
            }
        )
        tasks.append(task)
    scoring.write_json(ref / "requests.json", {"tasks": tasks, "catalog": catalog})
    scoring.write_json(ref / "generations.json", {"tasks": old_trace})
    v2digest = scoring._sha(ref / "requests.json")
    scoring.write_json(
        ref / "scorecard.json",
        {"requests_sha256": v2digest, "proposals": old_rows, "baselines": baselines, "same_source_controls": {}},
    )
    digests = scoring.input_digests(limited, catalog)
    digests[source["url"]] = scoring.data_digest(ext.to_frame())
    scoring.write_json(ref / "source_receipts.json", [{"url": u, "effective_sha256": d} for u, d in digests.items()])
    requests = {
        "experiment": scoring.SELECTIVE_EXPERIMENT,
        "reference_requests_sha256": v2digest,
        "reference_generations_sha256": scoring._sha(ref / "generations.json"),
        "catalog": catalog,
        "tasks": tasks,
    }
    scoring.write_json(out / "requests.json", requests)
    trace = _trace(requests, scoring._sha(out / "requests.json"))
    for task in tasks[:-1]:
        value = "ext" if task["arm"] == "web" else "market"
        completion = "{}" if task["interface"] == "typed" else json.dumps({"repairs": [{"slot": 2, "formula": value}]})
        trace["tasks"].append(_response(task, completion))
    scoring.write_json(out / "generations.json", trace)
    monkeypatch.setattr(scoring, "build_selective_requests", lambda reference: requests)
    monkeypatch.setattr(scoring, "load_returns", lambda cache: panel)
    monkeypatch.setattr(scoring, "load_external", lambda record, cache, index: ext.reindex(index))
    monkeypatch.setattr(scoring, "record_sources", lambda *args, **kwargs: None)
    report = scoring.score_selective(tmp_path, out, ref)
    assert report == scoring.read_json(out / "scorecard.json")
    full, partial = report["proposals"][:2]
    missing = report["proposals"][-1]
    assert full["selective_strict"]["status"] == "scored"
    assert full["selective_partial"]["score"] == full["selective_strict"]["score"]
    assert partial["selective_strict"]["status"] == "invalid" and partial["selective_strict"]["score"]["gain"] == 0
    assert partial["selective_partial"]["score"] == partial["first_valid_only"]["score"]
    assert missing["selective_partial"]["status"] == "missing" and missing["first_valid_only"]["status"] == "scored"
    assert all(full[p]["score"]["n_eval"] == full["original_whole"]["score"]["n_eval"] for p in scoring.POLICIES)
    assert report["overall"]["initial_valid_slots"] == report["overall"]["initial_invalid_slots"] == 8
    assert (
        report["overall"]["selective_locked_rows_unchanged"]
        == report["overall"]["selective_lock_opportunities_observed"]
        == 7
    )
    assert report["overall"]["selective_invalid_slots_repaired"] == 4
    assert report["by_interface"]["typed"]["policies"]["selective_partial"]["missing"] == 1
    assert report["development_results_previously_observed"]
    assert report["generations_sha256"] == hashlib.sha256((out / "generations.json").read_bytes()).hexdigest()
