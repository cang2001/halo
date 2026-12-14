"""Select and freeze feature programs before scoring the Beijing air-quality test year."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.beijing_air import DESIGN_END, INPUTS, LAST_DAY, PROVENANCE, STATIONS, load_air
from competition.forecast_pilot.belgian_lasso import _path, _scale
from competition.forecast_pilot.headroom_uncertainty import paired_block_gain
from competition.forecast_pilot.kernel_features import FittedProgram, fit_program, parse_program
from competition.forecast_pilot.kernel_generation import audit

HERE = Path(__file__).parent / "results" / "beijing-kernels"
TRAIN_START = "2013-03-15"
TEST_START = "2016-03-01"
FOLDS = (("2015-03-01", "2015-09-01"), ("2015-09-01", TEST_START))
RATIOS = (0.30, 0.10, 0.03, 0.01, 0.003, 0.001)
ARMS = ("selection", "construction")
RANDOM_SEED = 20261207


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        path.write_bytes(gzip.compress(data, mtime=0))
    else:
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def raw_features(frame):
    raw = frame.loc[:, list(INPUTS)]
    lags = [raw.shift(offset).add_suffix(f"_d{offset + 1}") for offset in (0, 1, 2, 6)]
    time = pd.DataFrame(index=raw.index)
    for name, phase in (("week", raw.index.dayofweek / 7), ("year", (raw.index.dayofyear - 1) / 365.25)):
        time[f"{name}_sin"] = np.sin(2 * np.pi * phase)
        time[f"{name}_cos"] = np.cos(2 * np.pi * phase)
    return pd.concat([*lags, time], axis=1)


def train_rows(frame, origin):
    return (frame.index >= TRAIN_START) & (frame.index < origin) & frame.target.notna().to_numpy()


def matrix(frame, raw, fitted):
    if fitted is None:
        return raw
    return pd.concat([raw, fitted.transform(frame.loc[:, list(INPUTS)])], axis=1)


def fit_station(frame, raw, specs, origin, stop, ratios, *, freeze=False):
    train = train_rows(frame, origin)
    valid = (frame.index >= origin) & (frame.index < stop) & frame.target.notna().to_numpy()
    fitted = fit_program(specs, frame.loc[:, list(INPUTS)], train) if specs else None
    design = matrix(frame, raw, fitted)
    x = design.to_numpy(float)
    y = frame.target.to_numpy(float)
    standardized = _scale(np.vstack((x[train], x[valid])), int(train.sum()))
    coef, y_center, y_scale, alpha_max = _path(standardized, y[train], ratios)
    predictions = y_center + y_scale * (standardized.valid @ coef)
    if freeze:
        if len(ratios) != 1:
            raise ValueError("A frozen station model needs a single preselected penalty")
        return {
            "columns": list(design),
            "kernel_state": fitted.to_dict() if fitted else None,
            "median": standardized.median.tolist(),
            "center": standardized.center.tolist(),
            "scale": standardized.scale.tolist(),
            "coef": coef[:, 0].tolist(),
            "y_center": y_center,
            "y_scale": y_scale,
            "alpha_max": alpha_max,
            "n_train": int(train.sum()),
        }
    return predictions, frame.index[valid], y[valid]


def predict_locked(frame, raw, state):
    fitted = FittedProgram.from_dict(state["kernel_state"]) if state["kernel_state"] is not None else None
    design = matrix(frame, raw, fitted)
    if list(design) != state["columns"]:
        raise ValueError("Prediction columns differ from the frozen model")
    x = design.to_numpy(float)
    x = (np.where(np.isnan(x), state["median"], x) - state["center"]) / state["scale"]
    return pd.Series(state["y_center"] + state["y_scale"] * (x @ state["coef"]), index=frame.index)


def task_card(cache):
    data = load_air(cache, end="2015-02-28")
    diagnostics = {}
    for station, frame in data.items():
        pred, dates, y = fit_station(frame, raw_features(frame), [], "2014-03-01", "2015-03-01", [0.03])
        residual = pd.Series(y - pred[:, 0], index=dates)
        train = frame.loc[train_rows(frame, "2014-03-01")]
        diagnostic = frame.loc[dates]
        high_pm = diagnostic.pm >= train.pm.quantile(0.75)
        low_wind = diagnostic.wind <= train.wind.quantile(0.25)
        diagnostics[station] = {
            "days": len(residual),
            "rmse": round(float(np.sqrt((residual**2).mean())), 2),
            "mean_actual_minus_predicted": round(float(residual.mean()), 2),
            "mean_residual_after_high_pm": round(float(residual[high_pm].mean()), 2),
            "mean_residual_after_low_wind": round(float(residual[low_wind].mean()), 2),
        }
    return {
        "forecast": "At a Beijing station, forecast tomorrow's largest within-day six-hour mean PM2.5 in micrograms/m³. "
        "The last observation is today's 23:00. A separate Lasso is fitted at each station.",
        "input_names": list(INPUTS),
        "inputs": "Each input at the forecast origin describes the just-completed day: pm=mean PM2.5, peak=highest "
        "six-hour mean PM2.5, last=23:00 PM2.5, pm10 and no2=daily mean concentrations; temp=temperature, "
        "dew=dew point, wind=wind speed, rain=precipitation total, pres=pressure. No target-day observations.",
        "baseline": "Baseline Lasso has all ten inputs at 1, 2, 3 and 7 days before the forecast day, plus weekly and "
        "annual sine and cosine. New features must complement this design. The same three programs apply at all stations.",
        "residuals": "Fitted through February 2014; independent March 2014–February 2015 errors. Positive residual means "
        "underprediction. High prior PM and low prior wind are relative to station training quartiles.",
        "diagnostics": diagnostics,
    }


def validate_bank(data, raws, specs):
    squared = np.zeros(len(RATIOS))
    n = 0
    for station, frame in data.items():
        for origin, stop in FOLDS:
            predictions, _, y = fit_station(frame, raws[station], specs, origin, stop, RATIOS)
            squared += np.square(predictions - y[:, None]).sum(axis=0)
            n += len(y)
    mse = squared / n
    best = int(np.argmin(mse))
    return {"mse": float(mse[best]), "ratio": RATIOS[best], "mse_by_ratio": mse.tolist(), "station_days": n}


def choose_winner(attempts, records, banks):
    valid = [name for name in attempts if records[name]["valid"]]
    return min(valid, key=lambda name: banks[records[name]["bank"]]["validation"]["mse"]) if valid else "raw"


def literal_selection(cell, completion, catalog):
    """Recover exact duplicated catalog IDs in an otherwise legal selection document."""
    if cell.get("valid"):
        return cell["expanded"], False
    if not cell.get("outer_shape"):
        return [], False
    document = json.loads(completion)
    clean = []
    for item in document["features"]:
        if (
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], str)
            and item[0] == item[1]
            and item[0] in catalog
        ):
            item = ["ref", item[0]]
        clean.append(item)
    try:
        specs = parse_program(json.dumps({"version": 2, "features": clean}), "selection", catalog, INPUTS)
    except ValueError:
        return [], False
    return specs, True


def greedy_catalog(catalog, evaluate):
    chosen, rounds = [], []
    for _ in range(3):
        scores = {k: evaluate([catalog[j] for j in [*chosen, k]])["mse"] for k in catalog if k not in chosen}
        chosen.append(min(scores, key=scores.get))
        rounds.append(scores)
    return chosen, rounds


def span_residuals(frame, raw, catalog_fit, construction_fit):
    if construction_fit["kernel_state"] is None:
        return []
    mask = train_rows(frame, TEST_START)
    full = FittedProgram.from_dict(catalog_fit["kernel_state"])
    proposed = FittedProgram.from_dict(construction_fit["kernel_state"])
    x = matrix(frame, raw, full).to_numpy()[mask]
    x = (np.where(np.isnan(x), catalog_fit["median"], x) - catalog_fit["center"]) / catalog_fit["scale"]
    y = proposed.transform(frame.loc[:, list(INPUTS)]).to_numpy()[mask]
    y -= y.mean(axis=0)
    # Report the unexplained fraction of centered column energy. A constant adds no direction.
    residual = y - x @ np.linalg.lstsq(x, y, rcond=1e-10)[0]
    total = np.square(y).sum(axis=0)
    return np.divide(np.square(residual).sum(axis=0), total, out=np.zeros_like(total), where=total > 0).tolist()


def forecast_trace_digest(requests, trace):
    """Bind the model fit to all forecast attempts independently of the formatting controls."""
    ordered = [task["id"] for task in requests["tasks"] if task["kind"] == "forecast"]
    ids = set(ordered)
    attempts = [a for a in trace["attempts"] if a["id"] in ids]
    rows = [r for r in trace["rows"] if r["id"] in ids]
    closed = trace.get("status") == "complete_with_missing" and [a["id"] for a in trace["attempts"]] == [
        t["id"] for t in requests["tasks"]
    ]
    if not ordered or [a["id"] for a in attempts] != ordered or (not closed and [r["id"] for r in rows] != ordered):
        raise ValueError("Wait for the complete first-attempt forecast panel before choosing forecasts")
    return digest(
        {
            "requests_sha256": trace["requests_sha256"],
            "preflight": trace["preflight"],
            "attempts": attempts,
            "rows": rows,
        }
    )


def design_study(cache, requests_path, trace_path, output):
    requests = read_json(requests_path)
    trace = read_json(trace_path)
    forecast_hash = forecast_trace_digest(requests, trace)
    catalog = read_json(HERE / "catalog.json")
    if requests["catalog"] != catalog or requests["task_card"] != read_json(HERE / "task_card.json"):
        raise ValueError("Prompt catalog or forecast card differs from the frozen version")
    output.mkdir(parents=True, exist_ok=True)
    audited = audit(requests_path, trace_path, output / "format-audit.json")
    data = load_air(cache, end=DESIGN_END)
    raws = {site: raw_features(frame) for site, frame in data.items()}
    records, banks = {}, {}

    def add(name, specs, **details):
        key = digest(specs)
        if key not in banks:
            banks[key] = {"specs": specs, "validation": validate_bank(data, raws, specs)}
        records[name] = {"bank": key, **details}

    add("raw", [])
    all_specs = list(catalog.values())
    add("catalog", all_specs)
    reference = parse_program((HERE / "reference.json").read_text(), "construction", catalog, INPUTS)
    add("analyst", reference)
    rng = np.random.default_rng(RANDOM_SEED)
    for n in range(1, 6):
        ids = rng.choice(list(catalog), size=3, replace=False).tolist()
        add(f"random_{n}", [catalog[k] for k in ids], refs=ids, valid=True)
    random_winner = choose_winner([f"random_{n}" for n in range(1, 6)], records, banks)
    greedy, rounds = greedy_catalog(catalog, lambda features: validate_bank(data, raws, features))
    add("greedy", [catalog[k] for k in greedy], refs=greedy)

    attempts = {arm: [] for arm in ARMS}
    literal_attempts = []
    replies = {row["id"]: row["completion"] for row in trace["rows"]}
    for task in requests["tasks"]:
        if task["kind"] != "forecast":
            continue
        arm = task["arm"]
        name = f"{arm}_{task['seed']}"
        if name in records:
            raise ValueError("A seed was assigned twice to the same forecast arm")
        cell = audited["cells"][task["id"]]
        valid = cell.get("valid", False)
        specs = cell["expanded"] if valid else []
        attempts[arm].append(name)
        add(
            name,
            specs,
            valid=valid,
            id=task["id"],
            error=cell.get("error"),
            kernel_count=sum(s[0] == "kernel" for s in specs),
            outside_catalog=sum(s not in all_specs for s in specs),
            new_kernels=sum(s[0] == "kernel" and s not in all_specs for s in specs),
        )
        if arm == "selection":
            alias = f"literal_selection_{task['seed']}"
            recovered, repaired = literal_selection(cell, replies.get(task["id"], ""), catalog)
            add(alias, recovered, valid=bool(recovered), repaired=repaired, id=task["id"])
            literal_attempts.append(alias)
    if any(len(names) != 5 for names in attempts.values()):
        raise ValueError("The pilot requires five attempts in both forecast arms")
    winners = {arm: choose_winner(names, records, banks) for arm, names in attempts.items()}
    literal_winner = choose_winner(literal_attempts, records, banks)
    winning = banks[records[winners["construction"]]["bank"]]["specs"]
    add("construction_without_kernels", [spec for spec in winning if spec[0] != "kernel"])
    add("catalog_plus_new", all_specs + [spec for spec in winning if spec not in all_specs])
    for bank in banks.values():
        bank["stations"] = {
            station: fit_station(
                frame, raws[station], bank["specs"], TEST_START, TEST_START, [bank["validation"]["ratio"]], freeze=True
            )
            for station, frame in data.items()
        }
    catalog_fit = banks[records["catalog"]["bank"]]["stations"]
    winner_fit = banks[records[winners["construction"]]["bank"]]["stations"]
    unexplained = {
        site: span_residuals(frame, raws[site], catalog_fit[site], winner_fit[site]) for site, frame in data.items()
    }
    payload = {
        "schema": "beijing_kernel_lasso_v1",
        "last_training_day": DESIGN_END,
        "source_sha256": PROVENANCE["sha256"],
        "requests_sha256": audited["requests_sha256"],
        "forecast_trace_sha256": forecast_hash,
        "alpha_ratios": RATIOS,
        "folds": FOLDS,
        "winners": winners,
        "random_winner": random_winner,
        "literal_selection_winner": literal_winner,
        "attempts": attempts,
        "literal_selection_attempts": literal_attempts,
        "methods": records,
        "banks": banks,
        "persistence_median": {
            site: float(f.loc[train_rows(f, TEST_START), "peak"].median()) for site, f in data.items()
        },
    }
    lock = {"sha256": digest(payload), "payload": payload}
    write_json(output / "fit.json.gz", lock)
    summary = {
        "lock_sha256": lock["sha256"],
        "winners": winners,
        "random_winner": random_winner,
        "literal_selection_winner": literal_winner,
        "greedy_rounds_validation_mse": rounds,
        "construction_fraction_outside_catalog_span": unexplained,
        "alpha_ratios": RATIOS,
        "methods": {
            name: {**record, **banks[record["bank"]]["validation"], "specs": banks[record["bank"]]["specs"]}
            for name, record in records.items()
        },
    }
    write_json(output / "validation.json", summary)
    return lock


def paired_comparison(candidate, comparator):
    observed = candidate.notna()
    if not observed.equals(comparator.notna()):
        raise ValueError("Forecast pairs have different observed target masks")
    ci = paired_block_gain(candidate.fillna(0), comparator.fillna(0), [14], seed=RANDOM_SEED)
    by_site = 1 - candidate.sum(axis=0) / comparator.sum(axis=0)
    halves = {}
    for name, rows in (("mar_aug", candidate.index < "2016-09-01"), ("sep_feb", candidate.index >= "2016-09-01")):
        halves[name] = float(1 - candidate.loc[rows].sum().sum() / comparator.loc[rows].sum().sum())
    return {**ci, "by_station": by_site.to_dict(), "by_half": halves}


def score_study(cache, lock_path, output):
    lock = read_json(lock_path)
    study = lock["payload"]
    if (
        lock["sha256"] != digest(study)
        or study["schema"] != "beijing_kernel_lasso_v1"
        or study["last_training_day"] != DESIGN_END
        or study["source_sha256"] != PROVENANCE["sha256"]
    ):
        raise ValueError("Frozen fit or data provenance mismatch")
    data = load_air(cache, end=LAST_DAY)
    by_site = {}
    for station in STATIONS:
        frame = data[station]
        raw = raw_features(frame)
        predictions = {
            key: predict_locked(frame, raw, bank["stations"][station]).loc[TEST_START:]
            for key, bank in study["banks"].items()
        }
        result = pd.DataFrame({k: predictions[v["bank"]] for k, v in study["methods"].items()})
        result["persistence"] = frame.peak.loc[TEST_START:].fillna(study["persistence_median"][station])
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Nonfinite predictions on the delivery calendar")
        result["target"] = frame.target.loc[TEST_START:]
        by_site[station] = result
    panel = pd.concat(by_site, names=["station", "delivery_day"]).sort_index()
    residuals = panel.drop(columns="target").sub(panel.target, axis=0)
    squared = residuals.pow(2)
    metrics = {}
    for name in squared:
        mse = float(squared[name].mean())
        metrics[name] = {
            "mse": mse,
            "mae": float(residuals[name].abs().mean()),
            "gain_vs_raw": float(1 - mse / squared.raw.mean()),
        }
    comparisons = {}
    sel, con = (study["winners"][arm] for arm in ARMS)
    for label, candidate, comparator in (
        ("construction_vs_selection", con, sel),
        ("construction_vs_literal_selection", con, study["literal_selection_winner"]),
        ("construction_vs_greedy", con, "greedy"),
        ("construction_vs_matched_random_search", con, study["random_winner"]),
        ("selection_vs_raw", sel, "raw"),
        ("construction_vs_raw", con, "raw"),
        ("catalog_vs_raw", "catalog", "raw"),
        ("analyst_vs_raw", "analyst", "raw"),
        ("construction_vs_without_kernels", con, "construction_without_kernels"),
        ("catalog_plus_new_vs_catalog", "catalog_plus_new", "catalog"),
    ):
        comparisons[label] = paired_comparison(
            squared[candidate].unstack("station"), squared[comparator].unstack("station")
        )
    primary = comparisons["construction_vs_selection"]
    counts = {
        arm: {
            "attempts": len(names),
            "valid": sum(study["methods"][n]["valid"] for n in names),
            "better_than_raw": sum(metrics[n]["gain_vs_raw"] > 0 for n in names),
            "halved_raw_mse": sum(metrics[n]["gain_vs_raw"] >= 0.5 for n in names),
        }
        for arm, names in study["attempts"].items()
    }
    score = {
        "lock_sha256": lock["sha256"],
        "test_period": [TEST_START, LAST_DAY],
        "observed_by_station": panel.target.groupby(level="station").count().to_dict(),
        "station_days": int(panel.target.count()),
        "winners": study["winners"],
        "random_winner": study["random_winner"],
        "literal_selection_winner": study["literal_selection_winner"],
        "attempt_counts": counts,
        "metrics": metrics,
        "comparisons": comparisons,
        "practical_gate_passed": primary["gain"] >= 0.02
        and primary["intervals"][0]["lower"] > 0
        and sum(v > 0 for v in primary["by_station"].values()) >= 2,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "scorecard.json", score)
    (output / "predictions.csv.gz").write_bytes(gzip.compress(panel.to_csv(float_format="%.12g").encode(), mtime=0))
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("card", "design", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name == "design":
            sub.add_argument("--requests", type=Path, default=HERE / "requests.json")
            sub.add_argument("--trace", type=Path, default=HERE / "generations.json")
        if name == "score":
            sub.add_argument("--lock", type=Path, default=HERE / "fit.json.gz")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "card":
            write_json(args.output / "task_card.json", task_card(args.cache))
        elif args.command == "design":
            design_study(args.cache, args.requests, args.trace, args.output)
        else:
            score_study(args.cache, args.lock, args.output)


if __name__ == "__main__":
    main()
