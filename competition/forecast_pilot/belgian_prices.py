"""Freeze Belgian feature-selection decisions on 2012–13 data and score the resulting 2014 forecasts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot.belgian_lasso import fit_banks
from competition.forecast_pilot.belgian_sources import PROVENANCE, load_panel
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.headroom_uncertainty import paired_block_gain
from competition.forecast_pilot.sources import formula

RECORDS = Path(__file__).parent / "results" / "belgian-prices"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def build_features(panel, definitions):
    """Compute each frozen three-formula bank from the series available at the previous auction."""
    if not panel.index.equals(pd.date_range(panel.index[0], panel.index[-1], freq="h")):
        raise ValueError("A 24-slot previous-day price shift requires a consecutive hourly benchmark index")
    available = {
        "be_previous": panel["be_price"].shift(24),
        "fr_previous": panel["fr_price"].shift(24),
        "fr_load": panel["fr_load"],
        "fr_generation": panel["fr_generation"],
        "de_renewables": panel["de_renewables"],
    }
    groups = {"control": pd.DataFrame(index=panel.index)}
    for bank, spec in {**definitions["sets"], "classical": definitions["classical"]}.items():
        if len(spec["formulas"]) != 3:
            raise ValueError(f"Expected three frozen formulas for {bank}")
        leaves = {name: available[raw] for name, raw in spec["inputs"].items()}
        values = {}
        for name, tree in spec["formulas"].items():
            expr = parse_expression(json.dumps(tree), "ext" in leaves)
            values[name] = formula(expr, leaves)
        groups[bank] = pd.DataFrame(values, index=panel.index)
    return groups


def _input_record():
    return {
        "protocol_sha256": _digest(RECORDS / "protocol.md"),
        "features_sha256": _digest(RECORDS / "features.json"),
        "source_files": PROVENANCE["files"],
    }


def _definitions():
    return json.loads((RECORDS / "features.json").read_bytes())


def freeze(cache, output):
    panel = load_panel(cache, end="2013-12-31")
    features = build_features(panel, _definitions())
    design, _ = fit_banks(panel, features, score=False)
    record = {**_input_record(), "last_fitting_day": "2013-12-31", "design": design}
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "fit.json.gz"
    lock.write_bytes(gzip.compress(_json(record), mtime=0))
    (output / "sources.json").write_bytes(_json(PROVENANCE))
    choices = {}
    runs = {**{f"{key}_control": value for key, value in design["baselines"].items()}, **design["banks"]}
    for name, run in runs.items():
        choices[name] = {
            key: run[key] for key in ("basis", "basis_columns", "features", "alpha_ratio", "validation_mse")
        }
        choices[name]["active_hours_by_feature"] = run["activity"]["active_hours_by_feature"]
    validation = {
        "winning_basis": design["winning_basis"],
        "winning_bank": design["winning_bank"],
        "folds": design["folds"],
        "refit": design["refit"],
        "choices": choices,
        "weekly_naive": design["weekly_naive"],
        "fit_sha256": _digest(lock),
    }
    (output / "validation.json").write_bytes(_json(validation))
    return lock


def _mse_comparison(daily, method):
    candidate = daily[[method]].set_axis(["loss"], axis=1)
    control = daily[["control"]].set_axis(["loss"], axis=1)
    result = paired_block_gain(candidate, control, (28,))
    return {"gain": result["gain"], "interval_95": result["intervals"][0]}


def summarize(predictions, names, chosen):
    """Score every frozen bank relative to identical control hours and retain paired daily losses."""
    index = pd.date_range("2014-01-01", "2014-12-31 23:00", freq="h")
    if not predictions.index.equals(index) or not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("All methods must give finite prices for the same 8,760 benchmark hours")
    errors = predictions.drop(columns="actual").sub(predictions["actual"], axis=0)
    days = index.normalize()
    daily_mse = errors.pow(2).groupby(days).mean()
    daily_mae = errors.abs().groupby(days).mean()
    periods = {"first_half": daily_mse.index.month <= 6, "second_half": daily_mse.index.month > 6}
    methods = {}
    for method in errors:
        halves = {}
        for label, rows in periods.items():
            means = daily_mse.loc[rows, [method, "control"]].mean().to_numpy()
            halves[label] = float(1.0 - means[0] / means[1])
        methods[method] = {
            "mse": float(daily_mse[method].mean()),
            "mae": float(daily_mae[method].mean()),
            "half_gains": halves,
            **_mse_comparison(daily_mse, method),
        }
    ref = methods["control"]["mse"]
    wins = [
        n for n in names if methods[n]["mse"] < ref and not np.isclose(methods[n]["mse"], ref, rtol=1e-10, atol=1e-12)
    ]
    halves = [n for n in names if methods[n]["mse"] <= ref / 2]
    both = [n for n in names if min(methods[n]["half_gains"].values()) > 0]
    primary = methods[chosen]
    report = {
        "test": ["2014-01-01", "2014-12-31"],
        "hours": len(index),
        "days": len(daily_mse),
        "methods": methods,
        "bank_names": list(names),
        "validation_selected": chosen,
        "point_wins": wins,
        "winning_both_halves": both,
        "at_least_50_percent_reduction": halves,
        "strictly_over_50_percent_reduction": [n for n in names if methods[n]["mse"] < ref / 2],
        "majority_improved": len(wins) > len(names) / 2,
        "best_observed_on_test": min(names, key=lambda n: methods[n]["mse"]),
        "selected_positive_both_halves_and_interval": chosen in both and primary["interval_95"]["lower"] > 0,
        "paired_bootstrap": {
            "unit": "whole delivery day",
            "circular_block_days": 28,
            "draws": 10_000,
            "seed": 20261207,
        },
    }
    losses = pd.concat({"mse": daily_mse, "mae": daily_mae}, axis=1)
    losses.columns = [f"{metric}_{method}" for metric, method in losses]
    return report, losses


def score(cache, lock, output):
    frozen = json.loads(gzip.decompress(lock.read_bytes()))
    if any(frozen.get(k) != v for k, v in _input_record().items()) or frozen["last_fitting_day"] != "2013-12-31":
        raise ValueError("The frozen fit, feature file, protocol and public source versions must match")
    definitions = _definitions()
    panel = load_panel(cache, end="2014-12-31")
    features = build_features(panel, definitions)
    design, predictions = fit_banks(panel, features, score=True, locked=frozen["design"])
    report, daily = summarize(predictions, list(definitions["sets"]), design["winning_bank"])
    output.mkdir(parents=True, exist_ok=True)
    report.update(fit_sha256=_digest(lock), basis=design["winning_basis"], **_input_record())
    hourly = predictions.to_csv(index_label="timestamp", float_format="%.17g").encode()
    report["hourly_csv_sha256"] = hashlib.sha256(hourly).hexdigest()
    (output / "hourly.csv.gz").write_bytes(gzip.compress(hourly, mtime=0))
    data = daily.to_csv(index_label="date", float_format="%.17g").encode()
    (output / "daily.csv.gz").write_bytes(gzip.compress(data, mtime=0))
    report["daily_csv_sha256"] = hashlib.sha256(data).hexdigest()
    (output / "scorecard.json").write_bytes(_json(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    design = commands.add_parser("design")
    evaluate = commands.add_parser("score")
    for command in (design, evaluate):
        command.add_argument("--cache", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "design":
        freeze(args.cache, args.output)
    else:
        score(args.cache, args.lock, args.output)


if __name__ == "__main__":
    main()
