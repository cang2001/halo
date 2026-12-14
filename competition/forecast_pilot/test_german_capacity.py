"""Receipt identity, denominators and leakage boundaries of the German checkpoint comparison."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import german_capacity as cap
from competition.forecast_pilot import german_evaluation as ev
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.german_capacity_models import SOURCE, capacity_requests
from competition.forecast_pilot.test_german_evaluation import synthetic_panel


def _dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    return path


def _frozen(tmp):
    payload = capacity_requests(SOURCE.read_bytes())
    return payload, _dump(tmp / "master.json", payload)


def _native(path, master_path, request, labels, count, *, own_request=False, time_limit=False):
    models = [s for s in request["models"] if s["label"] in labels]
    specs = {s["label"]: s for s in models}
    tasks = {t["id"]: t for t in request["tasks"]}
    order = [o for o in request["order"] if o["model"] in labels]
    source = (
        _dump(path / "requests.json", {**request, "models": models, "order": order}) if own_request else master_path
    )
    trace = {
        "models": models,
        "order": order,
        "requests_sha256": cap.gp.digest(source),
        "call_id": f"test-{path.name}",
        **{k: request[k] for k in ("experiment", "seed", "chat_template_kwargs", "sampling")},
        "image": cap.IMAGE,
        "device": "cuda:0",
        "dtype": "torch.bfloat16",
        "status": "complete" if count == len(order) and not time_limit else "interrupted",
        "preflight": {
            "dtype": "torch.bfloat16",
            "device": "cuda:0",
            "gpu_count": 1,
            "gpu_name": "NVIDIA H100 80GB HBM3",
            "gpu_compute_capability": [9, 0],
            "gpu_native_bf16": True,
        },
        "rows": [],
        "model_loads": [],
    }
    for n, cell in enumerate(order[:count]):
        label, tid = cell["model"], cell["task_id"]
        spec, task = specs[label], tasks[tid]
        template, prefill = cap.frozen.native_generation(label)
        # Native templates and EOS vocabularies may legitimately differ between checkpoints.
        native_eos = 113 + [m["label"] for m in request["models"]].index(label)
        complete = not (time_limit and n == count - 1)
        completion = cap.check.CONTROL if tid.endswith("scarcity") else '"r"'
        trace["rows"].append(
            {
                **cell,
                "hub_id": spec["hub_id"],
                "revision": spec["revision"],
                "seconds": 0.25,
                "has_external": True,
                "seed": 0,
                "messages": task["messages"],
                "chat_template_kwargs": template,
                "assistant_prefill": prefill,
                "messages_sha256": task["messages_sha256"],
                "original_messages_sha256": task["messages_sha256"],
                "input_ids": [5, 9],
                "input_tokens": 2,
                "output_ids": [7, native_eos] if complete else [7],
                "output_tokens": 2 if complete else 1,
                "max_new_tokens": 80,
                "eos_token_ids": [native_eos],
                "ended_eos": complete,
                "truncated": not complete,
                "finish_reason": "eos" if complete else "time_limit",
                "completion": completion,
                "expression": parse_expression(completion, True),
                "parse_error": None,
            }
        )
    for s in models:
        if any(r["model"] == s["label"] for r in trace["rows"]):
            trace["model_loads"].append({**s, "dtype": "torch.bfloat16", "device": "cuda:0", "status": "released"})
    return trace, _dump(path / "generations.json", trace)


def test_full_native_and_projected_per_checkpoint_batches(tmp_path):
    req, full = _frozen(tmp_path)
    labels = [m["label"] for m in req["models"]]
    _, entire = _native(tmp_path / "full", full, req, labels, len(req["order"]))
    _, all_rows, _ = cap.verified_generations(full, [entire])
    assert list(all_rows) == [(r["model"], r["task_id"]) for r in req["order"]]
    _, a = _native(tmp_path / "scope-a", full, req, labels[:1], 6, own_request=True)
    _, b = _native(tmp_path / "scope-b", full, req, labels[1:], len(req["order"]) - len(req["tasks"]))
    _, separate, receipts = cap.verified_generations(full, [a, b])
    assert all_rows == separate
    assert receipts[0]["requests_sha256"] != receipts[1]["requests_sha256"]
    with pytest.raises(ValueError, match="Duplicate first attempt"):
        cap.verified_generations(full, [a, entire])
    stage = cap._load(a.parent / "requests.json")
    stage["tasks"][0]["messages"][1]["content"] += "different prompt"
    _dump(a.parent / "requests.json", stage)
    with pytest.raises(ValueError, match="stage request"):
        cap.verified_generations(full, [a])


@pytest.mark.parametrize("n_early", [0, 2])
def test_later_checkpoint_allowed_only_after_genuine_failure_and_full_native_prefix(tmp_path, n_early):
    req, master = _frozen(tmp_path)
    names = [s["label"] for s in req["models"][:2]]
    raw, path = _native(tmp_path / "failed-stage", master, req, names, 2 * len(req["tasks"]))
    raw["status"] = "complete_with_failures"
    raw["rows"] = raw["rows"][:n_early] + raw["rows"][len(req["tasks"]) :]
    first_load = raw["model_loads"][0]
    first_load.update(status="failed", stage="decode" if n_early else "download", error="fixture error")
    if not n_early:
        first_load.pop("dtype")
    _, observed, _ = cap.verified_generations(master, [_dump(path, raw)])
    assert sum(k[0] == names[1] for k in observed) == len(req["tasks"])
    assert sum(k[0] == names[0] for k in observed) == n_early
    first_load["status"] = "released"
    raw["status"] = "interrupted"
    with pytest.raises(ValueError, match="genuine prefix"):
        cap.verified_generations(master, [_dump(path, raw)])


@pytest.mark.parametrize(
    "edit,match",
    [
        (lambda t: t["rows"][0]["messages"][1].update(content="changed"), "Frozen prompt"),
        (lambda t: t["rows"][0].update(revision="bad"), "Frozen prompt"),
        (lambda t: t["rows"][0].update(assistant_prefill="unregistered content"), "Frozen prompt"),
        (lambda t: t["rows"][0].update(ended_eos=False), "Termination"),
        (lambda t: t["rows"][0].update(expression="market"), "formula parse"),
        (lambda t: t["preflight"].update(gpu_native_bf16=False), "preflight"),
        (lambda t: t["model_loads"][0].update(device="cpu"), "model-load"),
        (lambda t: t["rows"].reverse(), "genuine prefix"),
        (lambda t: t.update(status="complete"), "genuine prefix"),
    ],
)
def test_reject_changes_to_trace_or_frozen_prompts(tmp_path, edit, match):
    req, full = _frozen(tmp_path)
    original, path = _native(tmp_path / "test", full, req, [req["models"][0]["label"]], 3)
    native = deepcopy(original)
    edit(native)
    _dump(path, native)
    with pytest.raises(ValueError, match=match):
        cap.verified_generations(full, [path])
    forged = deepcopy(req)
    forged["tasks"][0]["messages"][0]["content"] += " after freeze"
    with pytest.raises(ValueError, match="archived six"):
        cap.verified_generations(_dump(tmp_path / "forged.json", forged), [path])


def test_interrupted_prefix_keeps_non_eos_and_separates_missing_economic_evidence(tmp_path, monkeypatch):
    req, full = _frozen(tmp_path)
    labels = [m["label"] for m in req["models"]]
    _, native = _native(tmp_path / "run", full, req, labels, 5, time_limit=True)
    panel, ext = synthetic_panel()
    monkeypatch.setattr(cap.gp, "load_data", lambda cache, end: (panel.loc[:end], {"outages": ext.loc[:end]}))
    evaluate = ev.evaluate_german

    def few_draws(*args, **kwargs):
        return evaluate(*args, draws=12, **kwargs)

    monkeypatch.setattr(ev, "evaluate_german", few_draws)
    out = tmp_path / "evaluated"
    result = cap.score_capacity(full, [native], tmp_path, out)
    assert (out / "scorecard.json").is_file()
    fixed, revised = (result["models"][labels[0]]["arms"][arm] for arm in ("fixed", "revised"))
    # The raw time-limited JSON happens to parse; it still costs an attempt and cannot supply a forecast.
    assert fixed["counts"]["returned"] == 3 and fixed["counts"]["compiled"] == 3
    assert fixed["counts"]["non_eos"] == 1 and fixed["counts"]["admitted"] == 1
    assert fixed["tickets"]["fixed_regime"]["finish_reason"] == "time_limit"
    assert not fixed["tickets"]["fixed_regime"]["admitted"]
    assert fixed["development"]["economic_evidence"] and (out / labels[0] / "fixed-daily.csv.gz").is_file()
    assert revised["counts"]["missing"] == 1 and revised["tickets"]["revised_regime"]["admitted"] is None
    assert (
        not revised["development"]["economic_evidence"]
        and revised["development"]["observed_development_comparison"] is None
    )
    scored = cap._load(out / labels[0] / "development.json")
    assert scored["arms"]["fixed"]["counts"]["invalid"] == 1
    assert scored["arms"]["revised"] is None and not (out / labels[0] / "revised-daily.csv.gz").exists()
    for model in labels[1:]:
        assert result["models"][model]["arms"]["fixed"]["counts"]["returned"] == 0
        assert cap._load(out / model / "development.json")["arms"] == {"fixed": None, "revised": None}
        assert not (out / model / "fixed-daily.csv.gz").exists()
    pair = next(
        p
        for p in result["comparisons"]
        if p["reference"] == (labels[0], "fixed") and p["candidate"] == (labels[0], "revised")
    )
    assert pair["counts"]["paired"] == 2 and pair["development"] is None


def test_partial_only_run_reads_2016_without_pricing_any_arm(tmp_path, monkeypatch):
    req, master = _frozen(tmp_path)
    labels = [m["label"] for m in req["models"]]
    _, path = _native(tmp_path / "short", master, req, labels, 2, time_limit=True)
    panel, ext = synthetic_panel()

    def design_only(cache, end):
        assert end == ev.DESIGN_END
        return panel.loc[:end], {"outages": ext.loc[:end]}

    monkeypatch.setattr(cap.gp, "load_data", design_only)
    result = cap.score_capacity(master, [path], tmp_path, tmp_path / "evaluated")
    assert all(
        not a["development"]["economic_evidence"] for m in result["models"].values() for a in m["arms"].values()
    )


def test_predeclared_head_to_head_resamples_same_calendar_and_respects_gains_direction():
    dates = pd.date_range(ev.FOLDS[0][0], ev.FOLDS[-1][1], freq="D")
    err = np.arange(1, len(dates) + 1, dtype=float)
    before = pd.DataFrame({"mse": err * err, "mae": err}, index=dates)
    after = before * [0.25, 0.5]
    odds = {
        f"fixed_{dim}": {"admitted": v} for (dim, _), v in zip(cap.gp.DIMENSIONS, [True, False, False], strict=True)
    }
    other = {
        f"fixed_{dim}": {"admitted": v} for (dim, _), v in zip(cap.gp.DIMENSIONS, [True, True, False], strict=True)
    }
    audits = {m: {"arms": {"fixed": {"tickets": t}}} for m, t in (("smaller", odds), ("larger", other))}
    smaller, larger = ("smaller", "fixed"), ("larger", "fixed")
    comparison = cap._matched(smaller, larger, audits, {smaller: before, larger: after})
    assert comparison["counts"] == {"paired": 3, "wins": 1, "losses": 0, "ties": 2}
    for period in [*comparison["development"]["folds"], comparison["development"]["pooled"]]:
        for key in ("gain", "lower", "upper"):
            assert period["mse"][key] == pytest.approx(0.75)
            assert period["mae"][key] == pytest.approx(0.5)
