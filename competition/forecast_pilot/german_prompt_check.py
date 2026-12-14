"""Prepare paired German price prompts and screen their formulas on 2016 inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from competition.forecast_pilot import german_evaluation as ev
from competition.forecast_pilot import german_prices as gp
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_scores import _message_digest
from competition.forecast_pilot.sources import formula

PILOT = Path(__file__).parent / "results" / "german-prices"
PROMPT = (
    "Under what hourly conditions could the same forecast have a different effect on price? "
    "Invent a feature for one such mechanism. The outage count is constant within each delivery day. "
    "Add or subtract quantities only when their units make sense together. "
    "Before replying, simplify your formula and imagine two plausible delivery hours with different values. "
    "If it collapses to a constant, a copy, or a weighted sum of the listed predictors, redesign it. "
    "If you rely on an absolute value for a change of slope, check that its argument can change sign. "
    "Choose denominators and rolling scales that are nonzero for most hours. "
    "Check the allowed names, argument counts, windows and depth. Return just the compact JSON expression."
)
CONTROL = '["mul","ext",["sub","market",["lag","market",2]]]'


def paired_requests(original):
    fixed = {t["id"]: t for t in original["tasks"] if t["id"].startswith("fixed_")}
    tasks = []
    for dimension, _ in gp.DIMENSIONS:
        task = fixed[f"fixed_{dimension}"]
        system, user = task["messages"]
        messages = [system, {**user, "content": user["content"] + "\n\n" + PROMPT}]
        revised = {
            **task,
            "id": f"revised_{dimension}",
            "messages": messages,
            "messages_sha256": _message_digest(messages),
        }
        tasks.extend((task, revised))
    order = [{"model": gp.LABEL, "task_id": t["id"], "mode": "hard"} for t in tasks]
    return {**original, "tasks": tasks, "order": order}


def screen(ticket, completion, ended_eos, inputs, bank, earlier):
    """Screen one completion against the controls and earlier proposals in the same arm."""
    reasons = [] if ended_eos else ["incomplete generation"]
    result = {"compiled": False, "admitted": False, "reasons": reasons}
    try:
        expr = parse_expression(completion, "ext" in inputs)
    except ValueError as exc:
        reasons.append(str(exc))
        return result
    result.update(compiled=True, formula=expr)
    try:
        inputs = {name: values.loc[: ev.DESIGN_END] for name, values in inputs.items()}
        observed = formula(expr, inputs)
        clean = observed.dropna()
        result.update(finite_hours=len(clean), distinct_values=clean.nunique())
        if len(clean) < 100 or len(clean) < 0.9 * len(observed):
            reasons.append("insufficient finite coverage")
        if result["distinct_values"] < 2:
            reasons.append("constant or empty on design hours")
        if reasons:
            return result
        admitted = {name: values for name, (values, kept) in earlier.items() if kept}
        stats = ev._feature(expr, inputs, bank | admitted)
    except ValueError as exc:
        reasons.append(str(exc))
        return result
    matches = ev._near_columns(observed, {name: values for name, (values, _) in earlier.items()})
    result.update(
        relative_projection_error=stats["design_linear_span_relative_rmse"],
        changes_when_outages_permuted=stats["changes_when_design_external_permuted"],
        near_existing=[name for name in stats["near_existing"] if name in bank],
        near_prior_attempts=matches,
    )
    if not stats["outside_design_linear_span"]:
        reasons.append("in the linear span of the controls and admitted proposals")
    if result["near_existing"]:
        reasons.append("near an existing predictor")
    if matches:
        reasons.append("repeats an earlier proposal in this arm")
    result["admitted"] = not reasons
    earlier[ticket] = (observed, result["admitted"])
    return result


def audit(records, cache):
    _, rows = gp.load_receipt(records)
    panel, sources = gp.load_data(cache, ev.DESIGN_END)
    inputs = ev._inputs(panel, sources["outages"])
    bank = ev._enriched(inputs)
    previous = defaultdict(dict)
    results = {}
    for ticket, row in rows.items():
        if row["mode"] != "hard":
            continue
        if not row["has_external"] or (
            row.get("source_choice_id") and (row.get("selected_source") or {}).get("id") != "outages"
        ):
            raise ValueError(f"This comparison requires the outage input at {ticket}")
        arm, _ = ticket.split("_", 1)
        results[ticket] = screen(ticket, row["completion"], row["ended_eos"], inputs, bank, previous[arm])
    return {
        "requests_sha256": gp.digest(records / "requests.json"),
        "generations_sha256": gp.digest(records / "generations.json"),
        "design_end": ev.DESIGN_END,
        "design_hours": len(panel),
        "baseline_columns": list(bank),
        "qwen": results,
        "assistant_control": {"json": CONTROL, **screen("control", CONTROL, True, inputs, bank, {})},
    }


def development(records, cache, output):
    """Replay both prompt arms with the existing 2016 selection rule and 2017 development folds."""
    requests, rows = gp.load_receipt(records)
    if requests != paired_requests(json.loads((PILOT / "requests.json").read_bytes())):
        raise ValueError("Development scoring requires the three frozen prompt pairs with the fixed outage source")
    for task in requests["tasks"]:
        row = rows[task["id"]]
        if row["messages"] != task["messages"] or row.get("source_choice_id") or not row["has_external"]:
            raise ValueError(f"Fixed-source prompt differs from the frozen request at {task['id']}")
    panel, sources = gp.load_data(cache, ev.FOLDS[-1][1])
    output.mkdir(parents=True, exist_ok=True)
    scorecard = {
        "requests_sha256": gp.digest(records / "requests.json"),
        "generations_sha256": gp.digest(records / "generations.json"),
        "non_eos_attempts": [ticket for ticket, row in rows.items() if not row["ended_eos"]],
        "arms": {},
    }
    for arm in ("fixed", "revised"):
        proposals = {}
        for dimension, _ in gp.DIMENSIONS:
            ticket = f"{arm}_{dimension}"
            row = rows[ticket]
            proposals[ticket] = row["completion"] if row["ended_eos"] else ""
        scorecard["arms"][arm] = ev.evaluate_german(
            panel, proposals, dict.fromkeys(proposals, sources["outages"]), daily_path=output / f"{arm}-daily.csv.gz"
        )
    gp.write_json(output / "scorecard.json", scorecard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--output", required=True, type=Path)
    replay = commands.add_parser("audit")
    replay.add_argument("--cache", required=True, type=Path)
    replay.add_argument("--records", default=PILOT, type=Path)
    replay.add_argument("--output", required=True, type=Path)
    score = commands.add_parser("development")
    score.add_argument("--cache", required=True, type=Path)
    score.add_argument("--records", default=PILOT / "prompt-check", type=Path)
    score.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        gp.write_json(args.output, paired_requests(json.loads((PILOT / "requests.json").read_text())))
    elif args.action == "audit":
        gp.write_json(args.output, audit(args.records, args.cache))
    else:
        development(args.records, args.cache, args.output)
