"""Freeze matched add-only and edit-plan prompts and retain each native Qwen reply."""

import argparse
import json
import logging
from pathlib import Path

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import kernel_generation as native

logger = logging.getLogger(__name__)
EXPERIMENT = "domain_feature_edits_v1"
ARMS = ("add", "edit")
INPUT_LIMIT = 1024
SAMPLING = {**native.SAMPLING, "n_predict": 240}
INPUTS = {
    **domain.INPUTS,
    "seoul": (*domain.INPUTS["bike"], "visibility1", "dew1", "solar1", "rain1", "snow1"),
}
BIKE = (
    "Predict the next hour's rented-bike count. hour, dow and month are calendar values. workday is an indicator "
    "and trend is a time index. lag1, lag2, lag24, lag25, lag168 and lag169 are past counts exactly that many "
    "clock hours before the target. Weather values describe the previous completed hour."
)
DESCRIPTIONS = {
    "bike": BIKE + " temp1, hum1 and wind1 are UCI-normalized temperature, humidity and wind speed.",
    "concrete": (
        "Predict concrete compressive strength in MPa. cement, slag, ash, water, plastic (superplasticizer), "
        "coarse and fine (aggregates) are amounts in kg/m³. age is curing time in days."
    ),
    "airfoil": (
        "Predict airfoil sound pressure level in dB. frequency is Hz. angle is angle of attack in degrees. "
        "chord is chord length in m. speed is air speed in m/s. thickness is suction-side boundary-layer "
        "displacement thickness in m."
    ),
    "seoul": BIKE
    + (
        " temp1 and dew1 are temperature and dew point in °C, hum1 is percent humidity, wind1 is m/s, "
        "visibility1 measures visibility in units of 10 m, solar1 is MJ/m², rain1 is mm, and snow1 is cm."
    ),
}
SYSTEM = "Design a small feature plan for Lasso using only the supplied task description. Output one JSON array."
BASELINE = (
    "The starting Lasso includes all numerical predictors and one-hot hour, dow and month when present. "
    "A separate analysis applies the same plan to a richer generic basis."
)
RULES = (
    "Return at most three action arrays in a single JSON array, with no commentary. "
    'An action is ["add","expr"], ["drop","column"], or ["replace","column","expr"]. '
    "Keep unspecified columns by default. [] keeps everything. Each formula uses only original input names, "
    "finite numeric literals from -10000 to 10000, parentheses, + - * /, and unary sq, pos, abs, log, sqrt, exp, "
    "sin, cos. Use protected division, positive-clipped natural log, nonnegative-clipped sqrt and bounded exp. "
    "The limit is 63 expression nodes and depth 12. Use a numeric literal such as 3.14159 for pi. "
    "Use sq() for squares. The ** operator is invalid. A raw identity or affine copy of one input is invalid. "
    "Across a plan, each input can be targeted only once by drop or replace. A replacement must reference its own target. It removes "
    "that target's default representations. Explicit formulas may still use a replaced column. No formula "
    "may use a dropped column. Actions are validated together."
)
EXAMPLES = (
    'Syntax examples for a separate toy input x, each a separate plan: [["add","sq(x)"]], '
    '[["drop","x"]], [["replace","x","log(x)"]].'
)
ARM_REQUEST = {
    "add": 'For this task you may use only ["add","expr"] actions. Choose useful additions to the starting model.',
    "edit": (
        "For this task you may add, drop or replace. Consider dropping a redundant original input or replacing "
        "one with a more suitable transformation when justified. Every action is optional."
    ),
}


def build_requests():
    tasks = []
    for j, seed in enumerate(domain.SEEDS):
        for i, (name, description) in enumerate(DESCRIPTIONS.items()):
            identifiers = json.dumps(INPUTS[name])
            common = "\n".join(
                [description, "Exact input identifiers, case sensitive: " + identifiers, BASELINE, RULES, EXAMPLES]
            )
            for arm in ARMS if (i + j) % 2 == 0 else ARMS[::-1]:
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": common + "\n" + ARM_REQUEST[arm]},
                ]
                tasks.append(
                    {
                        "id": f"{name}/{arm}/{seed}",
                        "kind": name,
                        "arm": arm,
                        "format": "actions",
                        "seed": seed,
                        "messages": messages,
                        "messages_sha256": native._hash_object(messages),
                    }
                )
    return {
        "experiment": EXPERIMENT,
        "checkpoint": native.CHECKPOINT,
        "runtime": native.RUNTIME,
        "sampling": SAMPLING,
        "tasks": tasks,
    }


def parse_outer(text):
    """Inspect the outer array while leaving the original JSON bytes available for the plan evaluator."""
    try:
        # Legal JSON numbers can exceed a machine float. Only the outer type and length are needed.
        value = json.loads(text, parse_float=str, parse_int=str, parse_constant=native._not_finite)
        if not isinstance(value, list):
            raise ValueError("Expected one JSON array")
    except (ValueError, TypeError, RecursionError) as exc:
        return {"array_valid": False, "action_count": None, "error": str(exc)}
    return {"array_valid": True, "action_count": len(value), "error": None}


def save_bank(requests, generations, output, audit_output):
    if len({p.resolve() for p in (requests, generations, output, audit_output)}) != 4:
        raise ValueError("Keep request, trace, bank and outer-audit paths distinct")
    req, checksum = domain.frozen(requests, build_requests)
    rows = domain.verified_rows(req, checksum, json.loads(generations.read_bytes()))
    arrays = {name: {arm: [] for arm in ARMS} for name in DESCRIPTIONS}
    audit = {}
    for task in req["tasks"]:
        row = rows.get(task["id"])
        text = "[]"
        if row is None:
            checked = {"array_valid": False, "action_count": None, "error": "Missing native completion"}
        else:
            checked = parse_outer(row["completion"])
            if row.get("outer_audit", checked) != checked:
                raise ValueError("Stored outer status differs from replay on the untouched reply")
            if checked["array_valid"]:
                text = row["completion"].strip()
        arrays[task["kind"]][task["arm"]].append(text)
        audit[task["id"]] = checked
    # Embed each already-parsed array verbatim. This also preserves malformed action values and extra entries.
    groups = []
    for name, arms in arrays.items():
        values = [f"{json.dumps(arm)}:[{','.join(plans)}]" for arm, plans in arms.items()]
        groups.append(f"  {json.dumps(name)}: {{{', '.join(values)}}}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name("." + output.name + ".tmp")
    tmp.write_text("{\n" + ",\n".join(groups) + "\n}\n", encoding="utf-8")
    tmp.replace(output)
    native._save(
        audit_output,
        {
            "experiment": EXPERIMENT,
            "requests_sha256": checksum,
            "trace_sha256": native._digest(generations),
            "bank_sha256": native._digest(output),
            "outer_status": audit,
        },
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True, type=Path)
    gen.add_argument("--runtime", required=True, type=Path)
    gen.add_argument("--resume", action="store_true", help="Visit only previously unstarted assignments.")
    bank = sub.add_parser("bank")
    bank.add_argument("--generations", required=True, type=Path)
    bank.add_argument("--audit-output", required=True, type=Path)
    for name, cmd in sub.choices.items():
        if name != "prepare":
            cmd.add_argument("--requests", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        logger.info("Requests SHA256 %s", domain.prepare(args.output, build_requests))
    elif args.command == "generate":
        domain.generate(
            args.requests,
            args.model,
            args.runtime,
            args.output,
            args.resume,
            build=build_requests,
            input_limit=INPUT_LIMIT,
            parse=parse_outer,
            audit_key="outer_audit",
        )
    else:
        save_bank(args.requests, args.generations, args.output, args.audit_output)


if __name__ == "__main__":
    main()
