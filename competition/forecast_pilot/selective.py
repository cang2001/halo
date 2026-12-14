"""Run or replay the comparison between selective formula repair and whole-proposal repair."""

import argparse
import hashlib
from pathlib import Path

from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.selective_repair import apply_repairs, repair_plan
from competition.forecast_pilot.selective_requests import REFERENCE_DIR, build_selective_requests
from competition.forecast_pilot.selective_scores import score_selective
from competition.forecast_pilot.validity import write_review_packet


def prepare(output, reference):
    write_json(output / "requests.json", build_selective_requests(reference))
    write_json(output / "source_receipts.json", read_json(reference / "source_receipts.json"))


def blind(output, reference):
    requests = build_selective_requests(reference)
    path = output / "requests.json"
    trace = read_json(output / "generations.json")
    if read_json(path) != requests or trace["requests_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("The trace and frozen selective repair requests differ")
    if trace["status"] != "complete":
        raise ValueError("A complete repair trace is required for the blind review packet")
    replies = {row["id"]: row["turns"][0]["completion"] for row in trace["tasks"]}
    if len(replies) != len(trace["tasks"]) or set(replies) != {task["id"] for task in requests["tasks"]}:
        raise ValueError("A unique model response is required for each repair request")
    sources = {record["symbol"]: record for record in requests["catalog"]}
    selected = []
    for task in requests["tasks"]:
        source = sources.get(task["source_symbol"])
        interface = task["interface"]
        plan = repair_plan(task["initial_completion"], interface, source is not None)
        merged = apply_repairs(plan, replies[task["id"]], interface, source is not None)
        selected.append((task["industry"], source, merged["features"]))
    write_review_packet(output, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "blind", "score"))
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output, args.reference)
    elif args.stage == "blind":
        blind(args.output, args.reference)
    elif args.cache is None:
        parser.error("--cache is required for score")
    else:
        score_selective(args.cache, args.output, args.reference)


if __name__ == "__main__":
    main()
