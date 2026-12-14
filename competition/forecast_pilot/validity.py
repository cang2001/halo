"""Prepare and replay the matched Qwen formula-format experiment on two development industries."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from competition.forecast_pilot.evaluation import ForecastEvaluator
from competition.forecast_pilot.formula_formats import TYPED_RULES
from competition.forecast_pilot.pilot import (
    DEVELOPMENT_END,
    FORMULA_RULES,
    catalog_listing,
    forecast_request,
    input_digests,
    parse_features,
    read_json,
    record_sources,
    write_json,
)
from competition.forecast_pilot.sources import load_catalog, load_returns
from competition.forecast_pilot.validity_scores import score_validity

LABELS = {"Chips": "Chips (Electronic Equipment)", "Rtail": "Rtail (Retail)"}
BLOCKS = (("Chips", "raw", 31), ("Rtail", "web", 31), ("Chips", "web", 47), ("Rtail", "raw", 47))


def build_requests(contexts, catalog):
    listings = catalog_listing(catalog)
    tasks = []
    formats = (("infix", FORMULA_RULES), ("typed", TYPED_RULES))
    for position, (industry, arm, seed) in enumerate(BLOCKS):
        for interface, rules in formats if position % 2 == 0 else reversed(formats):
            item = forecast_request(industry, LABELS[industry], contexts[industry], arm, seed, listings, rules)
            item.update(id=f"{item['id']}-{interface}", interface=interface)
            tasks.append(item)
    return {"experiment": "formula_validity_v2", "tasks": tasks, "catalog": catalog}


def prepare_validity(cache, output):
    returns = load_returns(cache).loc[:DEVELOPMENT_END]
    catalog = load_catalog(cache)
    contexts = {industry: ForecastEvaluator(returns, industry).context() for industry in LABELS}
    write_json(output / "requests.json", build_requests(contexts, catalog))
    record_sources(cache, output, input_digests(returns, catalog))


def blind_packet(output):
    """Strip interface, scores and proposer identity before reviewing the meaning of each frozen feature."""
    trace = read_json(output / "generations.json")
    digest = hashlib.sha256((output / "requests.json").read_bytes()).hexdigest()
    if trace["requests_sha256"] != digest or trace["status"] not in {"complete", "interrupted"}:
        raise ValueError("A finished or interrupted trace from these requests is required for the review packet")
    selected = []
    for row in trace["tasks"]:
        rows = []
        if row["selected"] in ("first", "second"):
            rows = parse_features(row["completion"])
        elif row["selected"] is None:
            # Passing the first probe freezes the answer even if its acknowledgment was interrupted.
            first = next((t for t in row["turns"] if t["kind"] == "features"), {})
            if first.get("validation", {}).get("valid"):
                rows = first["validation"]["features"]
        selected.append((row["industry"], row.get("source_record"), rows))
    write_review_packet(output, selected)


def write_review_packet(output, selected):
    features = {}
    for industry, source, rows in selected:
        for feature in rows:
            tree = ast.parse(feature["formula"].strip(), mode="eval")
            entry = {
                "industry": LABELS[industry],
                "formula": ast.unparse(tree),
                "name": feature["name"],
                "rationale": feature["rationale"],
            }
            if any(isinstance(node, ast.Name) and node.id == "ext" for node in ast.walk(tree)):
                entry["ext"] = f"{source['symbol']} ({source['title']}), observed before the forecast date"
            feature_id = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:12]
            features[feature_id] = {"id": feature_id, **entry}
    write_json(
        output / "review_packet.json",
        {
            "task": "At the market close, forecast average squared industry returns over the next five sessions on a log scale.",
            "inputs": "r is today's industry return. market is the equal-weight mean of industry returns.",
            "rubric": (
                "Compare the formula with its rationale. Mark it matches, partly matches, or does not match. "
                "Check the direction, operations and time window. Record one reason for each rating."
            ),
            "features": [features[key] for key in sorted(features)],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "blind", "score"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "blind":
        blind_packet(args.output)
    elif args.cache is None:
        parser.error("--cache is required for prepare and score")
    elif args.stage == "prepare":
        prepare_validity(args.cache, args.output)
    else:
        score_validity(args.cache, args.output)


if __name__ == "__main__":
    main()
