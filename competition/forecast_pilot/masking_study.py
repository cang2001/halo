"""Test whether feature gains need variable meaning: masked and named prompts for Qwen and a frontier model.

Masked cards keep the ten-task prompt word for word except the title, description and input meanings, which
become generic, and the identifiers, which become x1..xk. Formulas are translated back to the real identifiers
and scored by the classical-ceiling selection, so masked and named arms differ only in what the model was told.
"""

import argparse
import ast
import json
import logging
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.ceiling_study import _score_task, _select_task, load_task
from competition.forecast_pilot.edit_evaluation import _first_min
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.suite_data import CARDS
from competition.forecast_pilot.suite_evaluation import _cluster_intervals

logger = logging.getLogger(__name__)
TASKS = suite.TASKS
EXPERIMENT = "masked_ten_task_feature_generation_v1"
MASKED_TITLE = "Numeric prediction task"
MASKED_DESCRIPTION = "Predict a numeric target from the anonymous numeric inputs listed below."
MASKED_MEANING = "numeric input"
FRONTIER_MODEL = "claude-opus-5-5"
FRONTIER_SAMPLES = (1, 2)
FRONTIER_TIMEOUT_SECONDS = 300
ARMS = ("qwen", "qwen_masked", "frontier", "frontier_masked")
PAIRS = (
    ("qwen_plan", "qwen_masked_plan"),
    ("frontier_plan", "frontier_masked_plan"),
    ("qwen_plan", "strong_champion"),
    ("qwen_masked_plan", "strong_champion"),
    ("frontier_plan", "strong_champion"),
    ("frontier_masked_plan", "strong_champion"),
    ("frontier_policy", "strong_champion"),
    ("frontier_masked_policy", "strong_champion"),
    ("qwen_policy", "strong_champion"),
    ("qwen_masked_policy", "strong_champion"),
)


def mask_cards(cards: dict) -> tuple[dict, dict]:
    """Return masked public cards for the ten tasks and, per task, the map from alias to real identifier."""
    masked, aliases = {}, {}
    for task in TASKS:
        names = list(cards[task]["inputs"])
        aliases[task] = {f"x{i}": name for i, name in enumerate(names, start=1)}
        masked[task] = {
            **cards[task],
            "title": MASKED_TITLE,
            "description": MASKED_DESCRIPTION,
            "inputs": dict.fromkeys(aliases[task], MASKED_MEANING),
        }
    return masked, aliases


def unmask_formula(formula: str, aliases: dict[str, str]) -> str:
    """Rename alias identifiers to real ones, leaving function names, unknown names and unparsable text alone."""
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return formula
    functions = {call.func for call in ast.walk(tree) if isinstance(call, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node not in functions and node.id in aliases:
            node.id = aliases[node.id]
    return ast.unparse(tree)


def build_masked_requests() -> dict:
    """Build the Qwen request batch from masked cards with the unmasked study's exact prompt template."""
    masked, _ = mask_cards(CARDS)
    return {**suite.build_requests("qwen", masked), "experiment": EXPERIMENT}


def qwen_bank(requests: Path, generations: Path) -> dict:
    """Parse the masked Qwen trace into two sets per task, translated back to real identifiers."""
    req, checksum = domain.frozen(requests, build_masked_requests)
    rows = domain.verified_rows(req, checksum, json.loads(generations.read_bytes()))
    _, aliases = mask_cards(CARDS)
    bank = {task: [] for task in TASKS}
    for assignment in req["tasks"]:
        row = rows.get(assignment["id"])
        strings = [] if row is None else domain.parse_slots(row["completion"])["strings"]
        task = assignment["kind"]
        bank[task].append([unmask_formula(f, aliases[task]) for f in strings])
    return bank


def _frontier_prompt(task: str, masked: bool) -> list[dict]:
    """Return the exact system and user messages Qwen received for this task and condition."""
    cards = mask_cards(CARDS)[0] if masked else CARDS
    batch = suite.build_requests("qwen", cards)
    return next(t["messages"] for t in batch["tasks"] if t["kind"] == task)


def call_frontier(messages: list[dict]) -> dict:
    """Ask the frontier model once, with no tools, settings or session, from an empty directory."""
    system, user = messages[0]["content"], messages[1]["content"]
    command = [
        "claude",
        "-p",
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--model",
        FRONTIER_MODEL,
        "--system-prompt",
        system,
        "--output-format",
        "json",
        user,
    ]
    started = datetime.now(UTC).isoformat()
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(
            command, cwd=empty, capture_output=True, text=True, timeout=FRONTIER_TIMEOUT_SECONDS, check=False
        )
    record = {"started_utc": started, "exit_code": done.returncode}
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        # A failed call is recorded as missing, as an interrupted Qwen call is; there are no retries.
        logger.warning("frontier call returned non-JSON output (exit %s)", done.returncode)
        return {**record, "error": done.stderr[-2000:] or done.stdout[-2000:]}
    keep = ("result", "is_error", "num_turns", "stop_reason", "modelUsage", "usage", "session_id", "total_cost_usd")
    return {**record, **{k: reply.get(k) for k in keep}}


def frontier(output: Path) -> dict:
    """Collect two independent frontier replies per task under each condition and save the raw trace."""
    if output.exists():
        raise FileExistsError("A frontier trace already exists; it is never regenerated in place")
    rows = []
    for masked in (False, True):
        for sample in FRONTIER_SAMPLES:
            for task in TASKS:
                messages = _frontier_prompt(task, masked)
                reply = call_frontier(messages)
                rows.append({"task": task, "masked": masked, "sample": sample, "messages": messages, **reply})
                logger.info("frontier %s masked=%s sample=%s exit=%s", task, masked, sample, reply["exit_code"])
    trace = {"model": FRONTIER_MODEL, "experiment": EXPERIMENT, "rows": rows}
    write_json(output, trace)
    return trace


def frontier_banks(trace_path: Path) -> tuple[dict, dict]:
    """Parse the frontier trace into named and masked banks with real identifiers."""
    trace = read_json(trace_path)
    _, aliases = mask_cards(CARDS)
    named, masked = ({task: [] for task in TASKS} for _ in range(2))
    for row in sorted(trace["rows"], key=lambda r: (r["masked"], r["sample"], TASKS.index(r["task"]))):
        text = row.get("result")
        strings = [] if not text or row.get("is_error") else domain.parse_slots(text)["strings"]
        if row["masked"]:
            masked[row["task"]].append([unmask_formula(f, aliases[row["task"]]) for f in strings])
        else:
            named[row["task"]].append(strings)
    return named, masked


def _policies(lock: dict) -> None:
    """Add each arm's plan and policy to the lock, chosen on validation exactly as the ceiling study chooses."""
    candidates, methods = lock["candidates"], lock["methods"]

    def choose(options):
        return options[_first_min([candidates[k]["validation_mse"] for k in options])]

    for arm in ARMS:
        ids = [k for k, c in candidates.items() if c.get("arm") == arm]
        methods[f"{arm}_plan"] = choose(ids)
        methods[f"{arm}_policy"] = choose([methods["strong_champion"], *ids])


def evaluate(
    cache: Path, suite_proposals: Path, qwen_masked: dict, frontier_named: dict, frontier_masked: dict, output: Path
):
    """Select on validation, score test, and compare masked with named arms on the same rows."""
    suite_bank = read_json(suite_proposals)
    results = {}
    with threadpool_limits(limits=1):
        for task in TASKS:
            bank = {
                "codex": suite_bank[task]["codex"],
                "qwen": suite_bank[task]["qwen"],
                "qwen_masked": qwen_masked[task],
                "frontier": frontier_named[task],
                "frontier_masked": frontier_masked[task],
            }
            development = load_task(task, cache, cache, include_test=False)
            lock = _select_task(task, development, bank)
            _policies(lock)
            directory = output / task
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "selection.json", {"sha256": _digest(lock), "payload": lock})
            scored = _score_task(
                task, load_task(task, cache, cache, include_test=True), lock, directory, family=len(TASKS)
            )
            panel = pd.read_csv(directory / scored["predictions_file"], dtype={"group": str, "row_id": str})
            methods = lock["methods"]
            losses = panel[list(dict.fromkeys(methods.values()))].sub(panel.target, axis=0) ** 2
            pairs = [(methods[a], methods[b]) for a, b in PAIRS if methods[a] != methods[b]]
            intervals = _cluster_intervals(
                losses, panel.group.to_numpy(), list(dict.fromkeys(pairs)), family=len(TASKS)
            )
            results[task] = {
                "n_test": scored["n_test"],
                "n_groups": scored["n_groups"],
                "mse": {alias: float(losses[cid].mean()) for alias, cid in methods.items()},
                "candidates": dict(methods),
                "active_formulas": {alias: scored["methods"][alias]["active_formulas"] for alias in methods},
                "comparisons": {
                    f"{a}_vs_{b}": intervals.get(
                        (methods[a], methods[b]), {"gain": 0.0, "lower": 0.0, "familywise_lower": 0.0}
                    )
                    for a, b in PAIRS
                },
            }
    record = {"schema": "feature_masking_v1", "family_size": len(TASKS), "tasks": results}
    write_json(output / "scorecard.json", record)
    return record


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--requests", type=Path, required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--requests", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--runtime", type=Path, required=True)
    gen.add_argument("--output", type=Path, required=True)
    front = commands.add_parser("frontier")
    front.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("evaluate")
    for flag in ("--cache", "--suite-proposals", "--requests", "--generations", "--frontier", "--output"):
        score.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        domain.prepare(args.requests, build_masked_requests)
    elif args.command == "generate":
        domain.generate(
            args.requests,
            args.model,
            args.runtime,
            args.output,
            build=build_masked_requests,
            input_limit=suite.INPUT_LIMIT,
        )
    elif args.command == "frontier":
        frontier(args.output)
    else:
        named, masked = frontier_banks(args.frontier)
        evaluate(
            args.cache, args.suite_proposals, qwen_bank(args.requests, args.generations), named, masked, args.output
        )


if __name__ == "__main__":
    main()
