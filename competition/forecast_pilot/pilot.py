"""Prepare the two forecasting tasks and score frozen feature proposals locally."""

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

from competition.forecast_pilot.evaluation import ForecastEvaluator
from competition.forecast_pilot.sources import (
    CBOE_CATALOG_URL,
    FRENCH_URL,
    formula,
    load_catalog,
    load_external,
    load_returns,
)

INDUSTRIES = ("Oil", "Banks")
SEEDS = (31, 47)
DESIGN_END = "2020-12-31"
DEVELOPMENT_END = "2023-12-31"
FEATURE_LIMIT = 2
PENALTIES = (0.0, 0.0025, 0.01)
NEAR_DUPLICATE_CORRELATION = 0.9999
MIN_VALIDATION_CONTRIBUTION = 0.001

SYSTEM = (
    "You are designing forecasting features for a fixed Lasso. Use the task and its historical "
    "error diagnostics to propose a small number of interpretable, complementary features. "
    "Return one JSON object matching the requested schema."
)
FORMULA_RULES = (
    "Use only +, -, *, /, numeric constants, parentheses and the named series. "
    "lag(x,n) reads n sessions ago. mean(x,n), std(x,n), min(x,n), max(x,n), zscore(x,n) use "
    "a trailing window ending today. n must be a literal integer from 1 to 120. "
    "abs(x) is absolute value. logabs(x) is log(abs(x)+1e-12). "
    "You may nest these operations to invent formulas. Choose one or two distinct features. "
    'Return exactly {"features":[{"name":"short_snake_case","formula":"expression",'
    '"rationale":"why this may address the forecasting task"}]}. '
    "Write a real expression using the supplied variable names."
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def data_digest(frame):
    content = frame.to_csv(date_format="%Y-%m-%d", float_format="%.12g", lineterminator="\n")
    return hashlib.sha256(content.encode()).hexdigest()


def input_digests(returns, catalog):
    records = json.dumps(catalog, sort_keys=True, separators=(",", ":"))
    return {FRENCH_URL: data_digest(returns), CBOE_CATALOG_URL: hashlib.sha256(records.encode()).hexdigest()}


def record_sources(cache, output, digests, *, verify_existing=False):
    path = output / "source_receipts.json"
    previous = {entry["url"]: entry for entry in read_json(path)} if verify_existing and path.exists() else {}
    receipts = []
    for url in sorted(digests):
        key = hashlib.sha256(url.encode()).hexdigest()
        metadata = cache / "sources" / f"{key}.json"
        # The generation trace binds the frozen catalog to the requests. Scoring needs only those catalog records.
        if url == CBOE_CATALOG_URL and verify_existing:
            receipt = previous.get(url) or (read_json(metadata) if metadata.exists() else {"url": url})
        else:
            receipt = read_json(metadata)
        old = previous.get(url)
        if old:
            if "effective_sha256" in old:
                matches = old["effective_sha256"] == digests[url]
            else:
                matches = old.get("sha256") == receipt.get("sha256")
            if not matches:
                raise ValueError(
                    f"Forecast-period observations or catalog records differ for {url}. Use the original cache."
                )
        receipts.append({**receipt, "effective_sha256": digests[url]})
    if previous.keys() - digests.keys():
        raise ValueError("A previously recorded source is unavailable for this replay")
    write_json(path, receipts)


def catalog_listing(catalog):
    if not catalog:
        raise ValueError("Cboe returned no discoverable daily price series")
    return "\n".join(f"{row['symbol']} | {row['title']} | {row['url']}" for row in catalog)


def forecast_request(industry, label, context, arm, seed, listings, rules):
    task = (
        f"After the US close, forecast the next five trading days' log mean squared return "
        f"for the {label} industry portfolio. Its same-day decimal return is r. "
        "market is the equal-weight mean of the available daily returns across the 49 industries. "
        f"The historical Lasso context is {json.dumps(context, sort_keys=True)}. "
    )
    item = {"id": f"{industry.lower()}-{arm}-{seed}", "industry": industry, "arm": arm, "seed": seed, "system": SYSTEM}
    inputs = "The available inputs are r and market. "
    if arm == "web":
        item["source_prompt"] = (
            task + "Choose one measured daily series to augment this model. The following "
            "records were retrieved from the publisher's public historical-data page. "
            'Return exactly {"symbol":"..."} using its listed symbol.\n' + listings
        )
        inputs = (
            "An external daily series from your preceding choice is available as ext. It is "
            "the latest published observation dated strictly before the forecast date. "
            "Use ext in at least one proposed formula if the source selection succeeded. "
        )
    item["prompt"] = task + inputs + rules
    return item


def prepare(cache, output):
    returns = load_returns(cache).loc[:DEVELOPMENT_END]
    catalog = load_catalog(cache)
    listings = catalog_listing(catalog)
    comparisons = {}
    tasks = []
    for industry in INDUSTRIES:
        comparisons[industry] = ForecastEvaluator(returns, industry).baselines()
        context = comparisons[industry]["context"]
        for arm in ("raw", "web"):
            for seed in SEEDS:
                tasks.append(forecast_request(industry, industry, context, arm, seed, listings, FORMULA_RULES))
    write_json(output / "baselines.json", comparisons)
    write_json(output / "requests.json", {"tasks": tasks, "catalog": catalog})
    record_sources(cache, output, input_digests(returns, catalog))
    for industry, row in comparisons.items():
        sys.stdout.write(
            f"{industry} baseline MSE {row['baseline']['mse']}, dictionary MSE {row['dictionary']['mse']}\n"
        )


def parse_features(completion):
    if not isinstance(completion, str):
        raise ValueError("missing model completion")
    answer = completion.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.DOTALL | re.IGNORECASE)
    parsed = json.loads(fence.group(1) if fence else answer)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    rows = parsed.get("features")
    if not isinstance(rows, list) or not 1 <= len(rows) <= FEATURE_LIMIT:
        raise ValueError("expected one or two features")
    names = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a feature object")
        name = row.get("name")
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]{0,63}", name) or name in names:
            raise ValueError("expected a distinct snake_case feature name")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("formula", "rationale")):
            raise ValueError("each feature needs a formula and a rationale")
        names.add(name)
    return rows


def near_equivalents(values, references):
    """Compare columns on design dates only. Affine copies are equivalent after standardization."""
    found = []
    for name, other in references.items():
        pair = pd.concat([values, other], axis=1).loc["2010":DESIGN_END].dropna()
        if len(pair) >= 100 and pair.nunique().min() > 1:
            correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1])
            if abs(correlation) >= NEAR_DUPLICATE_CORRELATION:
                found.append(name)
    return found


def score_features(completion, inputs, reference):
    rows = parse_features(completion)
    additions = {}
    audit = []
    for row in rows:
        expr = row["formula"]
        values = formula(expr, inputs)
        design = values.loc["2010":DESIGN_END].dropna()
        if len(design) < 100 or design.nunique() < 2:
            raise ValueError(f"{row['name']} has insufficient variation or coverage in design data")
        audit.append(
            {
                **row,
                "uses_external": any(
                    isinstance(node, ast.Name) and node.id == "ext" for node in ast.walk(ast.parse(expr.strip()))
                ),
                "near_dictionary": near_equivalents(values, reference),
                "near_prior_proposal_feature": near_equivalents(values, additions),
            }
        )
        additions[row["name"]] = values
    return additions, audit


def source_control(evaluator, external, count):
    levels = {"external_level": external}
    if count == 2:
        levels["external_change_5"] = external.diff(5)
    return evaluator.evaluate(levels)


def replay_with_more_starting_features(evaluator, supplied, reference, additions):
    """Hold the proposals and forecast dates fixed, and give the Lasso two additional starting columns."""
    combined = evaluator.evaluate({**supplied, **{f"generated/{key}": value for key, value in additions.items()}})
    return {
        "mse": combined["mse"],
        "gain": 1 - combined["mse"] / reference["mse"],
        "validation_gain": 1 - combined["validation_mse"] / reference["validation_mse"],
        "n_eval": combined["n_eval"],
    }


def summarize(candidates):
    summary = {}
    for industry in INDUSTRIES:
        for arm in ("raw", "web"):
            assigned = [row for row in candidates if row["industry"] == industry and row["arm"] == arm]
            scored = [row for row in assigned if row["status"] in {"scored", "invalid"}]
            valid = [row for row in scored if row["status"] == "scored"]
            # An invalid answer leaves the downstream forecast at its baseline. Infrastructure failures are missing.
            gains = [row.get("score", {}).get("gain", 0.0) for row in scored]
            entry = {
                "assigned": len(assigned),
                "valid": len(valid),
                "invalid": len(scored) - len(valid),
                "missing": len(assigned) - len(scored),
                "mean_development_gain": sum(gains) / len(gains) if gains else None,
                "external_sets": sum(any(f["uses_external"] for f in row["features"]) for row in valid),
                "reward_selections": [],
            }
            for weight in PENALTIES if scored else ():
                choices = [(0.0, "baseline", 0.0)]
                for row in valid:
                    score = row["score"]
                    reward = score["validation_gain"] - weight * row["low_contribution_count"]
                    choices.append((reward, row["id"], score["gain"]))
                reward, selected, gain = max(choices, key=lambda choice: choice[0])
                entry["reward_selections"].append(
                    {
                        "weight": weight,
                        "selected_on_validation": selected,
                        "validation_reward": reward,
                        "development_gain": gain,
                    }
                )
            summary[f"{industry}/{arm}"] = entry
    return summary


def score_run(cache, output, generations):
    request_path = output / "requests.json"
    requests = read_json(request_path)
    trace = read_json(generations)
    if trace["requests_sha256"] != hashlib.sha256(request_path.read_bytes()).hexdigest():
        raise ValueError("generation trace belongs to a different request file")
    generated = trace["tasks"]
    by_id = {row["id"]: row for row in generated}
    requested = {row["id"] for row in requests["tasks"]}
    if len(by_id) != len(generated) or by_id.keys() - requested:
        raise ValueError("duplicate or unexpected generation ID")
    catalog = {row["symbol"]: row for row in requests["catalog"]}
    returns = load_returns(cache).loc[:DEVELOPMENT_END]
    digests = input_digests(returns, requests["catalog"])
    market = returns.mean(axis=1)
    evaluators = {industry: ForecastEvaluator(returns, industry) for industry in INDUSTRIES}
    candidates = []
    controls = {}
    supplied = {
        industry: {name: evaluator.dictionary[name] for name in ("market_log_rv_5", "downside_log_rv_22")}
        for industry, evaluator in evaluators.items()
    }
    expanded = {industry: evaluator.evaluate(supplied[industry]) for industry, evaluator in evaluators.items()}
    for item in requests["tasks"]:
        industry, arm = item["industry"], item["arm"]
        row = {key: item[key] for key in ("id", "industry", "arm", "seed")}
        candidates.append(row)
        result = by_id.get(item["id"])
        if result is None or not any(turn["kind"] == "features" for turn in result["turns"]):
            row.update(status="missing", error="no completed model call")
            continue
        if (result["industry"], result["arm"], result["seed"]) != (industry, arm, item["seed"]):
            raise ValueError(f"generation metadata differs from request for {item['id']}")
        symbol = result.get("source_symbol")
        row["source_symbol"] = symbol
        inputs = {"r": returns[industry], "market": market}
        if arm == "web":
            if not isinstance(symbol, str) or symbol not in catalog:
                row.update(status="invalid", error="model did not select a valid published series")
                continue
            if result["source_record"] != catalog[symbol]:
                raise ValueError(f"source record differs from the original lookup for {item['id']}")
            try:
                inputs["ext"] = load_external(catalog[symbol], cache, returns.index)
                digests[catalog[symbol]["url"]] = data_digest(inputs["ext"].to_frame())
            except (OSError, ValueError) as exc:
                row.update(status="source_unavailable", error=str(exc))
                continue
            row["source_controls"] = {}
            for size in (1, 2):
                key = f"{industry}/{symbol}/{size}"
                if key not in controls:
                    controls[key] = source_control(evaluators[industry], inputs["ext"], size)
                row["source_controls"][str(size)] = key
        try:
            additions, audit = score_features(result["completion"], inputs, evaluators[industry].dictionary)
        except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
            row.update(status="invalid", error=str(exc))
            continue
        metrics = evaluators[industry].evaluate(additions)
        row["expanded_start"] = replay_with_more_starting_features(
            evaluators[industry], supplied[industry], expanded[industry], additions
        )
        low_contribution = sum(
            bool(f["near_prior_proposal_feature"])
            or metrics["validation_drop_one_gain"][f["name"]] <= MIN_VALIDATION_CONTRIBUTION
            for f in audit
        )
        row.update(status="scored", score=metrics, features=audit, low_contribution_count=low_contribution)
        if arm == "web":
            row["same_source_control"] = row["source_controls"][str(len(additions))]
    report = {
        "proposals": candidates,
        "same_source_controls": controls,
        "expanded_start_baselines": expanded,
        "summary": summarize(candidates),
    }
    record_sources(cache, output, digests, verify_existing=True)
    write_json(output / "scorecard.json", report)
    for task, result in report["summary"].items():
        sys.stdout.write(f"{task} valid {result['valid']}, mean development gain {result['mean_development_gain']}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.cache, args.output)
    else:
        score_run(args.cache, args.output, args.generations or args.output / "generations.json")


if __name__ == "__main__":
    main()
