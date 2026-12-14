"""Freeze twelve matched description-only prompts and collect local CPU Qwen formula proposals."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from competition.forecast_pilot import kernel_generation as native
from competition.forecast_pilot.domain_formulas import compile_feature

logger = logging.getLogger(__name__)
EXPERIMENT = "domain_formula_generation_v1"
ARMS = ("qwen", "qwen_demo")
SEEDS = (17, 83)
TOKEN_LIMIT = 190
SAMPLING = {**native.SAMPLING, "n_predict": TOKEN_LIMIT}
SYSTEM = "Design up to 3 useful derived Lasso features. JSON array of formula strings only."
GRAMMAR = (
    "Use listed names, numbers within ±10000, + - * / (), unary sq,pos,abs,log,sqrt,exp,sin,cos. "
    "Protected /, positive-clipped natural log, nonnegative sqrt, clipped exp. No **. Max 63 nodes, depth 12."
)
DEMOS = 'Examples: wall paint area (w,h) ["w*h"]; tank emptying time (volume,flow) ["volume/flow"].'
CARDS = {
    "bike": (
        "Next-hour bike rentals. hour,dow,month one-hot; workday,trend; "
        "lag1,lag2,lag24,lag25,lag168,lag169: counts at exact target-hour lags. "
        "temp1,hum1,wind1: prior completed hour, UCI-normalized."
    ),
    "concrete": (
        "Predict concrete compressive strength (MPa). Ingredients cement,slag,ash,water,plastic,coarse,fine "
        "are kg/m³; plastic is superplasticizer, coarse and fine are aggregates. age is days."
    ),
    "airfoil": (
        "Predict airfoil sound pressure level (dB). frequency in Hz; angle of attack in degrees; "
        "chord in m; speed in m/s; thickness is suction-side boundary-layer displacement in m."
    ),
}
INPUTS = {
    "bike": (
        "hour",
        "dow",
        "month",
        "workday",
        "trend",
        "lag1",
        "lag2",
        "lag24",
        "lag25",
        "lag168",
        "lag169",
        "temp1",
        "hum1",
        "wind1",
    ),
    "concrete": ("cement", "slag", "ash", "water", "plastic", "coarse", "fine", "age"),
    "airfoil": ("frequency", "angle", "chord", "speed", "thickness"),
}


def build_requests(cards=CARDS, experiment=EXPERIMENT):
    """Build both prompt arms for every card at each seed, alternating arm order across cards and seeds."""
    tasks = []
    for j, seed in enumerate(SEEDS):
        for i, (domain, card) in enumerate(cards.items()):
            for arm in ARMS if (i + j) % 2 == 0 else ARMS[::-1]:
                question = "\n".join([card, GRAMMAR] + ([DEMOS] if arm == "qwen_demo" else []))
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
                tasks.append(
                    {
                        "id": f"{domain}/{arm}/{seed}",
                        "kind": domain,
                        "arm": arm,
                        "format": "array",
                        "seed": seed,
                        "messages": messages,
                        "messages_sha256": native._hash_object(messages),
                    }
                )
    return {
        "experiment": experiment,
        "checkpoint": native.CHECKPOINT,
        "runtime": native.RUNTIME,
        "sampling": SAMPLING,
        "tasks": tasks,
    }


def prepare(path, build=build_requests):
    obj = build()
    data = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("A different request batch already occupies the output path")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    freeze = path.with_suffix(".sha256")
    checksum = native._digest(path)
    line = f"{checksum}  {path.name}\n"
    if freeze.exists():
        if freeze.read_text() != line:
            raise ValueError("Earlier request digest differs")
    else:
        with freeze.open("x") as stream:
            stream.write(line)
    return checksum


def frozen(path, build=build_requests):
    checksum = native._digest(path)
    expected = path.with_suffix(".sha256").read_text()
    obj = json.loads(path.read_bytes())
    if expected != f"{checksum}  {path.name}\n" or obj != build():
        raise ValueError("Request bytes, task order or prompt content differ from the freeze")
    return obj, checksum


def parse_slots(text):
    """Keep original strings among the first three slots. The common scorer binds and evaluates the formulas."""
    try:
        obj = json.loads(text, object_pairs_hook=native._unique_object, parse_constant=native._not_finite)
        if not isinstance(obj, list):
            raise ValueError("Expected a JSON array")
    except (ValueError, TypeError, RecursionError) as exc:
        return {"array_valid": False, "error": str(exc), "slots": [], "strings": []}
    slots, strings = [], []
    for i, value in enumerate(obj):
        error = None
        if i >= 3:
            error = "Beyond the three assigned proposal slots"
        elif not isinstance(value, str):
            error = "Expected a formula string"
        else:
            strings.append(value)
        slots.append({"position": i + 1, "value": value, "error": error})
    return {"array_valid": True, "error": None, "slots": slots, "strings": strings}


def generate(
    path,
    model,
    runtime,
    output,
    resume=False,
    *,
    build=build_requests,
    input_limit=TOKEN_LIMIT,
    parse=parse_slots,
    audit_key="slot_audit",
):
    req, checksum = frozen(path, build)
    sampling = req["sampling"]
    info = native._runtime_info(model, runtime)
    identity = {"experiment": req["experiment"], "requests_sha256": checksum, "preflight": info, "sampling": sampling}
    if output.exists():
        if not resume:
            raise FileExistsError("Existing trace requires explicit resume of unstarted tasks")
        trace = json.loads(output.read_bytes())
        if any(trace.get(k) != v for k, v in identity.items()):
            raise ValueError("Existing raw trace has different hardware, request or sampling provenance")
    else:
        trace = {**identity, "started_utc": native._utc(), "allocations": [], "attempts": [], "rows": []}
    attempted = [a["id"] for a in trace["attempts"]]
    if attempted != [t["id"] for t in req["tasks"][: len(attempted)]]:
        raise ValueError("Prior attempts must be a unique prefix of the frozen assignment")
    pending = req["tasks"][len(attempted) :]
    if not pending:
        if trace["status"] == "interrupted":
            trace["status"] = "complete" if len(trace["rows"]) == len(attempted) else "complete_with_missing"
            native._save(output, trace)
        return trace
    log = output.with_name(f"{output.stem}-runtime-{len(trace['allocations']) + 1}.log")
    alloc = {"log": log.name, "started_utc": native._utc()}
    trace["allocations"].append(alloc)
    trace["status"] = "running"
    native._save(output, trace)
    try:
        with native._server(model, runtime, log) as (host, flags):
            alloc["cpu_flags"] = ["--device", "none", "--gpu-layers", "0", "--offline"]
            if (
                "--offline" not in flags
                or flags[flags.index("--device") + 1] != "none"
                or flags[flags.index("--gpu-layers") + 1] != "0"
            ):
                raise ValueError("Expected the frozen CPU-only, offline runtime")
            alloc["threads"] = int(flags[flags.index("--threads") + 1])
            for task in pending:
                text, ids = native._prompt(host, task["messages"])
                if len(ids) > input_limit:
                    raise ValueError(f"Prompt for {task['id']} exceeds the declared input budget")
                attempt = {"id": task["id"], "started_utc": native._utc(), "status": "started"}
                trace["attempts"].append(attempt)
                native._save(output, trace)
                row = native._decode(host, task, text, ids, sampling)
                trace["rows"].append(row)
                attempt.update(status="returned", ended_utc=native._utc())
                native._save(output, trace)
                native._verify_row(task, row, sampling)
                row[audit_key] = parse(row["completion"])
                native._save(output, trace)
                logger.info("%s: %d output tokens, %s", task["id"], row["output_tokens"], row["stop_reason"])
        trace["status"] = "complete" if len(trace["rows"]) == len(req["tasks"]) else "complete_with_missing"
    except BaseException as exc:
        trace["status"] = "interrupted"
        alloc["error_type"] = type(exc).__name__
        raise
    finally:
        alloc["ended_utc"] = native._utc()
        if log.exists():
            alloc["log_sha256"] = native._digest(log)
        native._save(output, trace)
    return trace


def verified_rows(req, checksum, trace):
    ids = [t["id"] for t in req["tasks"]]
    if (
        trace["requests_sha256"] != checksum
        or trace["experiment"] != req["experiment"]
        or trace["sampling"] != req["sampling"]
        or trace["preflight"]["checkpoint"] != native.CHECKPOINT
        or trace["preflight"]["device"] != "CPU"
        or trace["status"] not in ("complete", "complete_with_missing")
        or [a["id"] for a in trace["attempts"]] != ids
    ):
        raise ValueError("Bank requires the first-attempt trace over every frozen task")
    rows = {row["id"]: row for row in trace["rows"]}
    if [key for key in ids if key in rows] != list(rows) or len(rows) != len(trace["rows"]):
        raise ValueError("Raw generations contain an unexpected or duplicate row")
    if (trace["status"] == "complete") != (len(rows) == len(ids)) or any(
        (a["status"] == "returned") != (a["id"] in rows) for a in trace["attempts"]
    ):
        raise ValueError("Completed-turn receipts disagree with the saved raw rows")
    for task in req["tasks"]:
        if task["id"] in rows:
            native._verify_row(task, rows[task["id"]], req["sampling"])
    return rows


def save_bank(path, trace_path, output, audit_output=None):
    req, checksum = frozen(path)
    rows = verified_rows(req, checksum, json.loads(trace_path.read_bytes()))
    bank = {domain: {arm: [] for arm in ARMS} for domain in CARDS}
    audits = {}
    for task in req["tasks"]:
        formulas = []
        row = rows.get(task["id"])
        if row is not None:
            checked = parse_slots(row["completion"])
            if "slot_audit" in row and checked != row["slot_audit"]:
                raise ValueError("Stored formula slots differ from replay on the raw completion")
            formulas = checked["strings"]
            if audit_output is not None:
                empty = pd.DataFrame(columns=INPUTS[task["kind"]], dtype=float)
                details = []
                for slot in checked["slots"]:
                    error = slot["error"]
                    if error is None:
                        try:
                            compile_feature(slot["value"], empty)
                        except ValueError as exc:
                            error = str(exc)
                    details.append({**slot, "error": error})
                audits[task["id"]] = {"outer_error": checked["error"], "slots": details}
        elif audit_output is not None:
            audits[task["id"]] = {"outer_error": "Missing native completion", "slots": []}
        bank[task["kind"]][task["arm"]].append(formulas)
    native._save(output, bank)
    if audit_output is not None:
        native._save(
            audit_output,
            {
                "requests_sha256": checksum,
                "trace_sha256": native._digest(trace_path),
                "bank_sha256": native._digest(output),
                "rows": audits,
            },
        )
    return bank


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("prepare")
    gen = subs.add_parser("generate")
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--runtime", type=Path, required=True)
    gen.add_argument("--resume", action="store_true")
    bank = subs.add_parser("bank")
    bank.add_argument("--generations", type=Path, required=True)
    bank.add_argument("--audit-output", type=Path)
    for command, p in subs.choices.items():
        if command != "prepare":
            p.add_argument("--requests", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        logger.info("Requests SHA256 %s", prepare(args.output))
    elif args.command == "generate":
        generate(args.requests, args.model, args.runtime, args.output, args.resume)
    else:
        save_bank(args.requests, args.generations, args.output, args.audit_output)


if __name__ == "__main__":
    main()
