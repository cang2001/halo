"""Replay frozen designer and Qwen features on 22-session industry forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_requests import MODELS
from competition.forecast_pilot.diagnostic_scores import _message_digest
from competition.forecast_pilot.evaluation import BASE_FEATURES, ForecastEvaluator
from competition.forecast_pilot.formula_formats import check_proposal
from competition.forecast_pilot.headroom_uncertainty import paired_block_gain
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

RECORDS = Path(__file__).resolve().parent / "results" / "designed-features"


def _trace_rows(requests_path, trace, industries):
    requests = read_json(requests_path)
    digest = hashlib.sha256(requests_path.read_bytes()).hexdigest()
    label, hub_id, revision = next(m for m in MODELS if m[0] == "july4b")
    model = {"label": label, "hub_id": hub_id, "revision": revision}
    settings = ("experiment", "models", "sampling", "seed", "chat_template_kwargs")
    if (
        trace["requests_sha256"] != digest
        or any(requests[key] != trace[key] for key in settings)
        or requests["models"] != [model]
        or [t["industry"] for t in requests["tasks"]] != industries
    ):
        raise ValueError("The generation receipt differs from the frozen requests or checkpoint")
    rows = trace["rows"]
    if [r["task_id"] for r in rows] != industries[: len(rows)] or (
        trace["status"] == "complete" and len(rows) != len(industries)
    ):
        raise ValueError("Missing, unexpected or repeated industry in the generation trace")
    if rows and not any(
        all(load.get(k) == v for k, v in model.items()) and load.get("status") in {"loaded", "released"}
        for load in trace["model_loads"]
    ):
        raise ValueError("Missing pinned checkpoint load for the observed generations")
    for task, row in zip(requests["tasks"], rows, strict=False):
        outputs = row["output_ids"]
        ended = bool(outputs) and outputs[-1] in row["eos_token_ids"]
        reason = (
            "eos" if ended else "length" if len(outputs) == requests["sampling"]["max_new_tokens"] else "time_limit"
        )
        if (
            row["model"] != label
            or (row["hub_id"], row["revision"]) != (hub_id, revision)
            or row["mode"] != "hard"
            or row["seed"] != requests["seed"]
            or row["messages_sha256"] != task["messages_sha256"]
            or row["messages_sha256"] != _message_digest(task["messages"])
            or not row["input_ids"]
            or len(row["input_ids"]) != row["input_tokens"]
            or len(row["output_ids"]) != row["output_tokens"]
            or row["output_tokens"] > requests["sampling"]["max_new_tokens"]
            or row["ended_eos"] is not ended
            or row["truncated"] is not (not ended)
            or row["finish_reason"] != reason
            or not isinstance(row["completion"], str)
        ):
            raise ValueError(f"Unexpected prompt, model or generation settings for {task['id']}")
    return {row["task_id"]: row for row in rows if row["finish_reason"] != "time_limit"}


def _assess(raw, inputs, evaluator):
    try:
        expr = parse_expression(raw, True)
    except ValueError as exc:
        return {}, {"expression": None, "status": "baseline_fallback", "reason": str(exc)}
    proposal = {"name": "generated", "formula": expr, "rationale": "Frozen single feature"}
    probe = check_proposal(json.dumps({"features": [proposal]}), "infix", True)
    if not probe["valid"]:
        return {}, {"expression": expr, "status": "baseline_fallback", "reason": probe["error"]}
    # Measure cancellation on unit-scale synthetic inputs so small genuine returns retain their native units.
    rng = np.random.default_rng(413)
    unit = {name: pd.Series(rng.uniform(-1, 1, 1024)) for name in ("r", "market")}
    unit["ext"] = pd.Series(rng.uniform(0.5, 1.5, 1024))
    resolved = formula(expr, unit).dropna()
    if resolved.empty:
        return {}, {
            "expression": expr,
            "status": "baseline_fallback",
            "reason": "Unit-scale probe has no finite values",
        }
    low, high = resolved.quantile([0.01, 0.99])
    tolerance = np.sqrt(np.finfo(float).eps) * max(1.0, abs(low), abs(high))
    if high - low <= tolerance:
        return {}, {
            "expression": expr,
            "status": "baseline_fallback",
            "reason": "The central 98% of the unit-scale probe is constant within floating-point tolerance",
        }
    verdict, _, audit = _real_check([proposal], inputs, evaluator.dictionary, None)
    if not verdict["valid"]:
        return {}, {"expression": expr, "status": "baseline_fallback", "reason": verdict["error"]}
    values = formula(expr, inputs)
    design = values.loc["2010":DESIGN_END]
    log_vix = formula("logabs(ext)", inputs).reindex(design.index)
    correlation = design.corr(log_vix)
    return {"generated": values}, {
        "expression": expr,
        "status": "scored",
        "reason": None,
        "near_dictionary_on_design": audit[0]["near_dictionary"],
        "changes_when_vix_reordered_on_design": audit[0]["changes_when_external_reordered"],
        "correlation_with_log_vix_on_design": float(correlation) if pd.notna(correlation) else None,
    }


def _score_industry(panel, market, vix, industry, protocol, qwen):
    ev = ForecastEvaluator(panel, industry, horizon=protocol["horizon"])
    inputs = {"r": ev.returns, "market": market, "ext": vix}
    additions, details = {}, {}
    for name, spec in protocol["proposals"].items():
        raw = json.dumps(spec["expression"], separators=(",", ":"))
        additions[name], details[name] = _assess(raw, inputs, ev)
        if details[name]["status"] != "scored":
            raise ValueError(f"Frozen designer feature {name} failed validation for {industry}")
    if qwen is None:
        details["qwen"] = {"expression": None, "status": "missing"}
    else:
        additions["qwen"], details["qwen"] = _assess(qwen["completion"], inputs, ev)
        if details["qwen"]["expression"] != qwen["expression"]:
            raise ValueError("The archived Qwen expression differs from the raw completion")

    primary = additions[protocol["designer_primary"]]
    log_vix = {"log_vix": formula("logabs(ext)", inputs)}
    dictionary = {k: ev.dictionary[k] for k in ev.dictionary if k not in BASE_FEATURES}
    controls = {
        "starting": {},
        "vix_level": {"vix_level": vix},
        "log_vix": log_vix,
        "market_realized": {"market_log_rv_22": dictionary["market_log_rv_22"]},
        "log_vix_market_return": {**log_vix, "market_return": market},
        "log_vix_designed": {**log_vix, **primary},
        "dictionary": dictionary,
        "dictionary_log_vix": {**dictionary, **log_vix},
        "dictionary_log_vix_designed": {**dictionary, **log_vix, **primary},
    }
    if controls.keys() != protocol["controls"].keys():
        raise ValueError("Control methods differ from the protocol")
    scores, losses = {}, {}
    for method, features in (controls | additions).items():
        scores[method], losses[method] = ev.evaluate_losses(features)
        if not losses[method].index.equals(losses["starting"].index):
            raise ValueError("All methods must forecast identical dates within each industry")
    splits = {}
    for name, fold in zip(("2018", "2019", "2020", "development"), [*ev.calibration, ev.development], strict=True):
        splits[name] = {
            "fit_rows": len(fold.train),
            "last_fit_label": ev.label_end.iloc[fold.train].max().date().isoformat(),
            "first_forecast": ev.returns.index[fold.score[0]].date().isoformat(),
            "last_forecast": ev.returns.index[fold.score[-1]].date().isoformat(),
            "last_scored_label": ev.label_end.iloc[fold.score].max().date().isoformat(),
        }
    return {"forecasts": scores, "feature_checks": details, "splits": splits}, pd.DataFrame(losses)


def score(cache, records, output, trace_path):
    protocol = read_json(records / "protocol.json")
    industries = protocol["industries"]
    rows = _trace_rows(records / "requests.json", read_json(trace_path), industries)
    panel = load_returns(cache).loc[:DEVELOPMENT_END]
    catalog = load_catalog(cache)
    (record,) = [entry for entry in catalog if entry["symbol"] == "VIX"]
    vix = load_external(record, cache, panel.index)
    digests = input_digests(panel, catalog)
    digests[record["url"]] = data_digest(vix.to_frame())
    receipts = read_json(records.parent / "capacity-format" / "source_receipts.json")
    if digests != {entry["url"]: entry["effective_sha256"] for entry in receipts}:
        raise ValueError("Input observations differ from the frozen pilot snapshots")
    record_sources(cache, output, digests, verify_existing=True)

    market = panel.mean(axis=1)
    sectors, losses = {}, {}
    for industry in industries:
        sectors[industry], losses[industry] = _score_industry(
            panel, market, vix, industry, protocol, rows.get(industry)
        )
        if not losses[industry].index.equals(losses[industries[0]].index):
            raise ValueError("The pooled forecast requires identical dates across industries")
    frame = pd.concat(losses, axis=1, names=["industry", "method"])
    frame.index.name = "forecast_date"
    frame.to_csv(
        output / "daily_squared_errors.csv.gz",
        float_format="%.15g",
        compression={"method": "gzip", "mtime": 0},
    )
    pooled = {}
    for method in frame.columns.get_level_values("method").unique():
        method_loss = frame.xs(method, level="method", axis=1)
        if list(method_loss.columns) == industries:
            pooled[method] = method_loss
    inference = protocol["inference"]
    contrasts = []
    for a, b in [protocol["primary_contrast"], *protocol["planned_comparisons"]]:
        stats = None
        if a in pooled and b in pooled:
            stats = paired_block_gain(
                pooled[a],
                pooled[b],
                [inference["primary_block_length"], *inference["sensitivity_block_lengths"]],
                draws=inference["bootstrap_draws"],
                seed=inference["seed"],
            )
        contrasts.append({"candidate": a, "comparator": b, "statistics": stats})
    output_data = {
        "experiment": protocol["experiment"],
        "horizon_sessions": protocol["horizon"],
        "industries": industries,
        "forecast_dates": [frame.index[0].date().isoformat(), frame.index[-1].date().isoformat()],
        "n_dates": len(frame),
        "n_industry_dates": len(frame) * len(industries),
        "pooled_mse": {method: float(loss.to_numpy().mean()) for method, loss in pooled.items()},
        "contrasts": contrasts,
        "by_industry": sectors,
    }
    write_json(output / "scorecard.json", output_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    score(args.cache, args.records, args.output, args.trace or args.records / "generations.json")


if __name__ == "__main__":
    main()
