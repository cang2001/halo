"""Score checkpoint and decoding-format effects on translation and open forecasting tasks."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_requests import EXPERIMENT, MODELS
from competition.forecast_pilot.evaluation import BASE_FEATURES, ForecastEvaluator
from competition.forecast_pilot.formula_formats import check_proposal
from competition.forecast_pilot.pilot import (
    DESIGN_END,
    DEVELOPMENT_END,
    data_digest,
    input_digests,
    read_json,
    record_sources,
    write_json,
)
from competition.forecast_pilot.sources import formula, load_catalog, load_external, load_returns
from competition.forecast_pilot.validity_scores import _real_check

MODES = ("free", "hard")
LABELS = tuple(m[0] for m in MODELS)
TOKEN_LIMIT = 80
EXPECTED_DATES = 748


def _message_digest(messages):
    return hashlib.sha256(
        json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _verified_rows(requests, trace, digest):
    roster = [{"label": label, "hub_id": hub, "revision": rev} for label, hub, rev in MODELS]
    expected = {
        "experiment": EXPERIMENT,
        "requests_sha256": digest,
        "models": roster,
        "device": "cpu",
        "require_bf16": True,
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 0,
        "sampling": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": TOKEN_LIMIT},
    }
    if (
        requests.get("models") != roster
        or requests.get("experiment") != EXPERIMENT
        or requests.get("max_new_tokens") != TOKEN_LIMIT
        or any(trace.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Checkpoint roster, model settings or request digest differs from the protocol")
    tasks = {t["id"]: t for t in requests["tasks"]}
    forecast_cells = {(t["industry"], t["has_external"]) for t in tasks.values() if t["kind"] == "forecast"}
    if (
        len(tasks) != len(requests["tasks"])
        or len(tasks) != 8
        or forecast_cells != set(product(("Food", "Trans"), (False, True)))
        or sum(t["kind"] == "translation" for t in tasks.values()) != 4
    ):
        raise ValueError("Expected four intent translations and both source conditions for Food and Trans")
    order = [(r["model"], r["task_id"], r["mode"]) for r in requests["order"]]
    if len(order) != len(set(order)) or set(order) != set(product(LABELS, tasks, MODES)):
        raise ValueError("Every checkpoint, task and decoding format must appear exactly once")
    rows = {(r["model"], r["task_id"], r["mode"]): r for r in trace["rows"]}
    if (
        len(rows) != len(trace["rows"])
        or list(rows) != order[: len(rows)]
        or (trace.get("status") == "complete" and len(rows) != len(order))
    ):
        raise ValueError("Duplicate, reordered, unexpected or omitted diagnostic generation")
    preflight = trace.get("preflight", {})
    if rows and (
        trace.get("dtype") != "torch.bfloat16"
        or preflight.get("dtype") != "torch.bfloat16"
        or not all(preflight.get(k) is True for k in ("cpu_native_bf16", "mkldnn_available", "mkldnn_enabled"))
    ):
        raise ValueError("Reported decodes require the bfloat16 CPU preflight")
    model_ids = {label: (hub, rev) for label, hub, rev in MODELS}
    loads = {r["label"]: r for r in trace["model_loads"]}
    input_ids = {}
    for (label, task_id, _), row in rows.items():
        receipt = loads.get(label, {})
        if (
            receipt.get("status") not in {"loaded", "released"}
            or (receipt.get("hub_id"), receipt.get("revision")) != model_ids[label]
        ):
            raise ValueError(f"Missing checkpoint-load receipt for {label}")
        if (
            (row.get("hub_id"), row.get("revision")) != model_ids[label]
            or row.get("seed") != 0
            or row.get("messages_sha256") != _message_digest(tasks[task_id]["messages"])
        ):
            raise ValueError(f"Checkpoint, seed or prompt mismatch for {label}/{task_id}")
        ids = row["input_ids"]
        if not ids or len(ids) != row["input_tokens"] or ids != input_ids.setdefault((label, task_id), ids):
            raise ValueError(f"Format conditions must have identical prompt token IDs for {label}/{task_id}")
        output = row["output_ids"]
        ended = bool(output) and output[-1] in row["eos_token_ids"]
        reason = "eos" if ended else "length" if len(output) == TOKEN_LIMIT else "time_limit"
        if (
            not isinstance(row.get("completion"), str)
            or len(output) != row["output_tokens"]
            or len(output) > TOKEN_LIMIT
            or row["ended_eos"] is not ended
            or row["truncated"] is not (not ended)
            or row["finish_reason"] != reason
        ):
            raise ValueError(f"Inconsistent generation length or EOS receipt for {label}/{task_id}")
    return tasks, order, rows


def _paths():
    """Generate three fixed target-independent numerical challenges for the four supplied intents."""
    n = 640
    pos = np.arange(n)
    rng = np.random.default_rng(7123)
    raw = {"r": rng.normal(0, 0.018, n), "market": rng.normal(0, 0.011, n), "ext": rng.lognormal(3, 0.3, n)}
    shifted = {
        "r": 0.013 * np.sin(pos / 5) + 0.07 * (pos % 59 == 0),
        "market": 0.02 * np.cos(pos / 19) - 0.011 * (pos % 17 == 0),
        "ext": 23 + 4 * np.sin(pos / 11) + (pos % 113 == 9) * 7,
    }
    gaps = {name: values.copy() for name, values in raw.items()}
    for i, values in enumerate(gaps.values()):
        values[80 + 27 * i : 83 + 27 * i] = np.nan
        values[270:320] = 5.0 if i == 2 else 0.0
    return {
        label: {k: pd.Series(v) for k, v in path.items()}
        for label, path in (("independent", raw), ("periodic_shocks", shifted), ("gaps_and_flat_segment", gaps))
    }


def _intent(expression, reference, paths):
    diagnostics = {}
    for label, inputs in paths.items():
        expected = formula(reference, inputs).to_numpy()
        ref_mask = np.isfinite(expected)
        if ref_mask.sum() < 100 or np.unique(expected[ref_mask]).size < 2:
            raise ValueError(f"Reference {reference!r} is degenerate on {label}")
        try:
            actual = formula(expression, inputs).to_numpy()
        except (ValueError, OverflowError, TypeError) as exc:
            diagnostics[label] = {"matches": False, "error": str(exc)}
            continue
        finite = np.isfinite(actual)
        together = ref_mask & finite
        mismatches = int(np.count_nonzero(finite != ref_mask))
        a, b = actual[together], expected[together]
        scale = float(np.quantile(np.abs(expected[ref_mask]), 0.9))
        match = (
            not mismatches
            and a.size >= 100
            and np.unique(a).size >= 2
            and np.allclose(a, b, rtol=1e-7, atol=1e-10 * scale)
        )
        diagnostics[label] = {
            "matches": bool(match),
            "shared_finite": int(a.size),
            "different_finite_mask": mismatches,
        }
    return all(p["matches"] for p in diagnostics.values()), diagnostics


def _decode(row, has_external):
    if row is None:
        return {"observed": False, "grammar_valid": None, "probe_valid": None, "expression": None}
    result = {
        k: row[k] for k in ("completion", "input_tokens", "output_tokens", "ended_eos", "truncated", "finish_reason")
    }
    result.update(observed=True, expression=None, grammar_valid=False, probe_valid=False)
    try:
        expr = parse_expression(row["completion"], has_external)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    # This wrapper supplies fields required by the existing probe. The generated response is the expression alone.
    feature = {"name": "generated", "formula": expr, "rationale": "Single expression under test"}
    verdict = check_proposal(json.dumps({"features": [feature]}), "infix", has_external)
    result.update(expression=expr, grammar_valid=True, probe_valid=verdict["valid"], error=verdict["error"])
    return result


def _forecast(row, evaluator, inputs, source_error, controls):
    row.update(
        status="missing" if not row["observed"] else "invalid",
        design_valid=None if not row["observed"] else False,
        active=False,
        near_dictionary=[],
        closest_dictionary=None,
        numeric_external_use=None,
        mentions_external=None,
    )
    additions = {}
    if row["probe_valid"]:
        feature = {"name": "generated", "formula": row["expression"], "rationale": "Single expression under test"}
        real, historical, audit = _real_check([feature], inputs, evaluator.dictionary, source_error)
        row.update(design_valid=real["valid"], error=real["error"])
        if real["valid"]:
            f = audit[0]
            values = historical["generated"].loc["2010":DESIGN_END].dropna()
            dictionary = evaluator.dictionary.reindex(values.index)
            eligible = dictionary.count().ge(100) & dictionary.nunique().gt(1)
            correlations = dictionary.loc[:, eligible].corrwith(values).dropna()
            if not correlations.empty:
                name = correlations.abs().idxmax()
                row["closest_dictionary"] = {
                    "name": name,
                    "signed_correlation": float(correlations[name]),
                    "common_rows": int(dictionary[name].count()),
                }
            row.update(
                near_dictionary=f["near_dictionary"],
                mentions_external=f["uses_external"],
                numeric_external_use=f["changes_when_external_reordered"],
            )
            try:
                additions = {"generated": formula(row["expression"], inputs)}
                row["status"] = "scored"
            except (ValueError, TypeError, OverflowError) as exc:
                row["error"] = str(exc)
        elif real["valid"] is None:
            row["status"] = "missing"
    score = evaluator.evaluate(additions)
    row.update(
        score=score,
        active="generated" in score["active"],
        near_baseline=[k for k in row["near_dictionary"] if k in BASE_FEATURES],
    )
    row["gain_vs_control"] = {
        name: 1 - score["mse"] / model["mse"] for name, model in controls.items() if model is not None
    }


def _summary(rows):
    measured = [r for r in rows if r["observed"]]
    result = {
        "assigned": len(rows),
        "recorded_calls": len(measured),
        "missing_calls": len(rows) - len(measured),
        "grammar_valid": sum(r["grammar_valid"] is True for r in rows),
        "probe_valid": sum(r["probe_valid"] is True for r in rows),
        "truncated": sum(r["truncated"] for r in measured),
    }
    if rows[0]["kind"] == "translation":
        result["numerically_correct"] = sum(r["intent_correct"] is True for r in rows)
        result["probe_valid_but_incorrect"] = sum(r["probe_valid"] is True and not r["intent_correct"] for r in rows)
    else:
        resolved = [r for r in rows if r["status"] != "missing"]
        result.update(
            resolved=len(resolved),
            scored=sum(r["status"] == "scored" for r in rows),
            invalid_fallbacks=sum(r["status"] == "invalid" for r in rows),
            active=sum(r["active"] for r in rows),
            positive_gain_sets=sum(r["status"] == "scored" and r["score"]["gain"] > 0 for r in rows),
            numerically_uses_vix=sum(r["numeric_external_use"] is True for r in rows),
            distinct_from_dictionary=sum(r["status"] == "scored" and not r["near_dictionary"] for r in rows),
            mean_mse_resolved=mean(r["score"]["mse"] for r in resolved) if resolved else None,
            mean_gain_resolved=mean(r["score"]["gain"] for r in resolved) if resolved else None,
            mean_gain_assigned_with_baseline_fallback=mean(r["score"]["gain"] for r in rows),
        )
    return result


def _pairs(scored, tasks, left, right):
    pairs = {}
    for task in tasks.values():
        a, b = (scored[m, task["id"], mode] for m, mode in (left, right))
        if task["kind"] == "translation":
            x, y = a["intent_correct"], b["intent_correct"]
        else:
            x, y = (r["score"]["gain"] if r["status"] != "missing" else None for r in (a, b))
        pairs[task["id"]] = {
            "kind": task["kind"],
            "left": x,
            "right": y,
            "right_minus_left": y - x if x is not None and y is not None else None,
        }
    return {
        "left": list(left),
        "right": list(right),
        "tasks": pairs,
        "mean_right_minus_left": {
            kind: mean(values)
            if (
                values := [
                    r["right_minus_left"]
                    for r in pairs.values()
                    if r["kind"] == kind and r["right_minus_left"] is not None
                ]
            )
            else None
            for kind in ("translation", "forecast")
        },
    }


def score_diagnostic(cache, output):
    """Replay the frozen trace and write scorecard.json without any model calls."""
    cache, output = Path(cache), Path(output)
    request_path = output / "requests.json"
    requests, trace = read_json(request_path), read_json(output / "generations.json")
    digest = hashlib.sha256(request_path.read_bytes()).hexdigest()
    tasks, order, generated = _verified_rows(requests, trace, digest)
    panel = load_returns(cache).loc[:DEVELOPMENT_END]
    catalog = load_catalog(cache)
    record = requests["catalog_entry"]
    if record not in catalog or record["symbol"] != "VIX":
        raise ValueError("The fixed VIX record differs from the original Cboe catalog")
    digests = input_digests(panel, catalog)
    source_error = None
    try:
        vix = load_external(record, cache, panel.index)
        digests[record["url"]] = data_digest(vix.to_frame())
    except (OSError, ValueError) as exc:
        vix, source_error = None, str(exc)
    if source_error:
        # Preserve the frozen unavailable-source receipt, while checking the observations used to score raw tasks.
        receipts = {r["url"]: r for r in read_json(output / "source_receipts.json")}
        if any(receipts[url]["effective_sha256"] != value for url, value in digests.items()):
            raise ValueError("Forecast observations differ from the frozen receipts")
    else:
        record_sources(cache, output, digests, verify_existing=True)
    market, paths = panel.mean(axis=1), _paths()
    for task in tasks.values():
        if task["kind"] == "translation":
            _intent(task["reference_formula"], task["reference_formula"], paths)
    evaluators, controls = {}, {}
    for industry in ("Food", "Trans"):
        ev = evaluators[industry] = ForecastEvaluator(panel, industry)
        baselines = ev.baselines()
        compact = baselines["compact_controls"]["1"]
        controls[industry] = {
            "starting": baselines["baseline"],
            "raw_level": ev.evaluate({"raw_return": panel[industry]}),
            "compact_one": compact["candidates"][compact["selected_index"]],
            "dictionary_34": baselines["dictionary"],
            "vix_level": ev.evaluate({"vix_level": vix}) if vix is not None else None,
        }
        if baselines["baseline"]["n_eval"] != EXPECTED_DATES:
            raise ValueError(f"Expected {EXPECTED_DATES} fixed development dates for {industry}")
    a, b = evaluators.values()
    if not a.returns.index[a.development.score].equals(b.returns.index[b.development.score]):
        raise ValueError("Food and Trans must use the same development origins")
    scored = {}
    for model, task_id, mode in order:
        task = tasks[task_id]
        actual = generated.get((model, task_id, mode))
        row = {
            "model": model,
            "task_id": task_id,
            "mode": mode,
            "kind": task["kind"],
            "has_external": task["has_external"],
            **_decode(actual, task["has_external"]),
        }
        if task["kind"] == "translation":
            row.update(
                reference_formula=task["reference_formula"], intent_correct=False if actual else None, numeric_paths={}
            )
            if row["probe_valid"]:
                row["intent_correct"], row["numeric_paths"] = _intent(
                    row["expression"], task["reference_formula"], paths
                )
        else:
            industry = row["industry"] = task["industry"]
            inputs = {"r": panel[industry], "market": market}
            if task["has_external"] and vix is not None:
                inputs["ext"] = vix
            comparators = {
                name: m for name, m in controls[industry].items() if name != "vix_level" or task["has_external"]
            }
            _forecast(row, evaluators[industry], inputs, source_error if task["has_external"] else None, comparators)
        scored[model, task_id, mode] = row
    report = {
        "experiment": EXPERIMENT,
        "requests_sha256": digest,
        "generations_sha256": hashlib.sha256((output / "generations.json").read_bytes()).hexdigest(),
        "development_period": "2021–2023",
        "numeric_challenges": list(paths),
        "source_replay_error": source_error,
        "rows": list(scored.values()),
        "controls": controls,
        "groups": {
            f"{m}/{mode}/{kind}": _summary(
                [r for r in scored.values() if (r["model"], r["mode"], r["kind"]) == (m, mode, kind)]
            )
            for m, mode, kind in product(LABELS, MODES, ("translation", "forecast"))
        },
        "format_pairs": {m: _pairs(scored, tasks, (m, "free"), (m, "hard")) for m in LABELS},
        "april_size_pairs": {mode: _pairs(scored, tasks, ("april4b", mode), ("april8b", mode)) for mode in MODES},
    }
    write_json(output / "scorecard.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score_diagnostic(args.cache, args.output)


if __name__ == "__main__":
    main()
