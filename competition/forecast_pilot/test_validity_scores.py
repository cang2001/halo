"""Test selection, snapshot controls and assigned denominators for the paired formula experiment."""

import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import validity_scores as scoring


def _tasks():
    return [
        {
            "id": f"{industry}-{arm}-{interface}",
            "industry": industry,
            "arm": arm,
            "interface": interface,
            "seed": 31 if (industry == "Chips") == (arm == "raw") else 47,
            "system": "system",
            "prompt": "forecast task",
            "source_prompt": "select a source",
        }
        for industry, arm, interface in product(scoring.INDUSTRIES, scoring.ARMS, scoring.INTERFACES)
    ]


def _turn(task, kind, completion, messages):
    source = kind == "source"
    return {
        "kind": kind,
        "call_id": f"source/{task['industry']}/{task['seed']}" if source else f"{task['id']}/{kind}",
        "seed": task["seed"] + {"source": 10000, "features": 0, "repair": 1}[kind],
        "completion": completion,
        "messages": messages,
        "output_tokens": 1,
        "output_token_ids": [23],
        "sampling": {
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
            "max_new_tokens": 48 if source else 512,
        },
    }


def _generation(task, source, first_answer, second_answer):
    raw = {k: task[k] for k in scoring.IDENTITY}
    turns = []
    prompt = task["prompt"]
    web = task["arm"] == "web"
    if web:
        messages = [{"role": "system", "content": "select"}, {"role": "user", "content": task["source_prompt"]}]
        source_turn = _turn(task, "source", json.dumps({"symbol": source["symbol"]}), messages)
        turns.append(source_turn)
        raw.update(source_symbol=source["symbol"], source_record=source, source_call_id=source_turn["call_id"])
        prompt += "\n\nResult of official series lookup:\n" + json.dumps(source, ensure_ascii=False)
    raw.update(turns=turns, selected=None, completion=None)
    messages = [{"role": "system", "content": task["system"]}, {"role": "user", "content": prompt}]
    first = _turn(task, "features", first_answer, messages)
    validation = scoring.check_proposal(first_answer, task["interface"], web)
    first["validation"] = validation
    turns.append(first)
    if second_answer is None:
        return raw
    if validation["valid"]:
        feedback = 'The formula passed the target-free validation probe. Reply exactly {"keep":true}.'
        chosen = validation
        raw["selected"] = "first"
        acknowledged = second_answer == '{"keep":true}'
        second_check = {"kind": "keep", "valid": acknowledged}
    else:
        feedback = (
            "The formula failed the target-free validation probe. "
            f"Diagnostics: {json.dumps(validation, ensure_ascii=False)}\n"
            "Correct the errors and return the full proposal in the original interface."
        )
        chosen = second_check = scoring.check_proposal(second_answer, task["interface"], web)
        raw["selected"] = "second" if chosen["valid"] else "baseline"
    s = _turn(
        task,
        "repair",
        second_answer,
        [*messages, {"role": "assistant", "content": first_answer}, {"role": "user", "content": feedback}],
    )
    s["validation"] = second_check
    turns.append(s)
    if chosen["valid"]:
        raw["completion"] = json.dumps({"features": chosen["features"]})
    return raw


def test_trace_guard_rejects_unpaired_calls_and_changed_options():
    tasks = _tasks()
    payload = {"experiment": scoring.EXPERIMENT, "tasks": tasks}
    trace = {**scoring.HEADER, "requests_sha256": "x", "tasks": []}
    scoring._assignments(payload, trace, "x")
    with pytest.raises(ValueError, match="frozen"):
        scoring._assignments(payload, trace, "y")
    tasks[0]["seed"] += 1
    with pytest.raises(ValueError, match="share a sampling seed"):
        scoring._assignments(payload, trace, "x")
    turn = _turn(tasks[0], "features", "?", [])
    turn["sampling"]["max_new_tokens"] -= 1
    with pytest.raises(ValueError, match="Sampling settings"):
        scoring._turns(tasks[0], {"turns": [turn]}, False)


@pytest.mark.parametrize(("interface", "expr"), [("infix", "r + ext"), ("typed", ["add", "r", "ext"])])
def test_two_real_interfaces_replay_to_a_source_dependent_column(interface, expr):
    task = {"id": "one", "seed": 31}
    answer = json.dumps(
        {"features": [{"name": "sum_returns", "formula": expr, "rationale": "Combine the observed return and index."}]}
    )
    turn = _turn(task, "features", answer, [])
    turn["validation"] = scoring.check_proposal(answer, interface, True)
    index = pd.bdate_range("2019-01-01", periods=270)
    r = pd.Series(np.sin(np.arange(len(index)) / 17), index=index)
    ext = pd.Series(np.cos(np.arange(len(index)) / 8), index=index)
    checked, additions, audit = scoring._attempt(turn, interface, True, {"r": r, "market": r, "ext": ext}, {}, None)
    assert checked["probe_valid"] is True and checked["real_valid"] is True
    np.testing.assert_allclose(additions["sum_returns"], r + ext)
    assert audit[0]["uses_external"] and audit[0]["changes_when_external_reordered"]


def test_later_overflow_cannot_change_historical_proposal_validity():
    index = pd.bdate_range("2019-01-01", "2022-12-31")
    r = pd.Series(np.linspace(0.01, 0.03, len(index)), index=index)
    r.loc["2021":] = 1e200
    feature = {"name": "squared", "formula": "r * r", "rationale": "Magnitude of the observed return."}
    checked, _, _ = scoring._real_check([feature], {"r": r}, {}, None)
    assert checked["valid"] is True
    with pytest.raises(ValueError, match="Nonfinite"):
        scoring.formula(feature["formula"], {"r": r})


def test_assignment_summary_distinguishes_repair_impact_from_infrastructure(tmp_path, monkeypatch):
    # The fixture controls the probe language while real dates, formula evaluation, Lasso fits and ablations run.
    def decode(text, interface):
        if text not in {"r", "market", "r + ext", "r + (ext - ext)", "probe_only_failure"}:
            raise ValueError("malformed")
        return [{"name": "proposal", "formula": "r" if text == "probe_only_failure" else text, "rationale": "reason"}]

    def check(text, interface, has_external):
        try:
            rows = decode(text, interface)
            if text == "probe_only_failure":
                raise ValueError("synthetic coverage")
        except ValueError as exc:
            return {"valid": False, "error": str(exc), "features": []}
        return {"valid": True, "error": None, "features": rows}

    monkeypatch.setattr(scoring, "normalize_proposal", decode)
    monkeypatch.setattr(scoring, "check_proposal", check)
    dates = pd.bdate_range("2009-01-01", "2024-03-01")
    rng = np.random.default_rng(4)
    r = rng.normal(size=len(dates)) / 100
    panel = pd.DataFrame({"Chips": r, "Rtail": -r}, index=dates)
    panel.loc["2024":] = np.inf
    monkeypatch.setattr(scoring, "load_returns", lambda cache: panel)
    source = {"symbol": "TEST", "title": "Test index", "url": "https://example.test/index.csv"}
    external_reads = []

    def external(record, cache, index):
        assert index.max().year == 2023
        external_reads.append(record["url"])
        return pd.Series(12 + np.cos(np.arange(len(index)) / 7), index=index, name=record["symbol"])

    monkeypatch.setattr(scoring, "load_external", external)
    monkeypatch.setattr(
        scoring,
        "record_sources",
        lambda c, out, digests, verify_existing: scoring.write_json(out / "source_receipts.json", digests),
    )
    tasks = _tasks()
    requests = {"experiment": scoring.EXPERIMENT, "catalog": [source], "tasks": tasks}
    scoring.write_json(tmp_path / "requests.json", requests)
    digest = hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest()
    answers = [
        ("probe_only_failure", "r"),
        ("market", "r"),
        ("r + (ext - ext)", '{"keep":true}'),
        ("?", "?"),
        None,
        ("?", None),
        ("r + ext", '{"keep":true}'),
        ("?", "r + ext"),
    ]
    generated = [
        _generation(task, source, *pair) for task, pair in zip(tasks, answers, strict=True) if pair is not None
    ]
    scoring.write_json(
        tmp_path / "generations.json",
        {**scoring.HEADER, "requests_sha256": digest, "status": "interrupted", "tasks": generated},
    )

    report = scoring.score_validity(tmp_path, tmp_path)
    assert report == scoring.read_json(tmp_path / "scorecard.json")
    repaired, frozen, cancelled, invalid, missing, interrupted, used, _ = report["proposals"]
    assert repaired["first_probe_valid"] is False and repaired["first_real_valid"] is True
    assert repaired["selected"] == "second" and repaired["final_real_valid"] is True
    assert frozen["selected"] == "first" and frozen["final_probe_valid"] is True
    assert frozen["final_real_valid"] is False and frozen["second"]["real_valid"] is True
    assert frozen["status"] == "invalid" and frozen["score"]["gain"] == 0
    assert invalid["status"] == "invalid" and set(invalid["source_controls"]) == {"1", "2"}
    assert missing["status"] == interrupted["status"] == "missing"
    assert missing["first_probe_valid"] is None and interrupted["first_probe_valid"] is False
    assert (
        cancelled["features"][0]["uses_external"] and not cancelled["features"][0]["changes_when_external_reordered"]
    )
    assert used["features"][0]["changes_when_external_reordered"]
    assert used["expanded_start"]["n_eval"] == used["score"]["n_eval"]
    assert external_reads == [source["url"]]
    assert source["url"] in scoring.read_json(tmp_path / "source_receipts.json")
    assert report["by_interface"]["typed"]["assigned"] == 4 and report["by_interface"]["typed"]["resolved"] == 3
    assert not report["pairs"]["Rtail/raw"]["both_resolved"]
