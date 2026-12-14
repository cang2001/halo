"""Test whether untuned Qwen knows the laws behind the tasks where strong models helped, and how often it uses them.

The probe asks Qwen to state each law and to write it as an expression, checked numerically. The sampling
check draws 32 feature replies per prompt and scores every set on validation rows only, against the classical
search and the strong-model sets, to estimate how often a sample reaches each level.
"""

import argparse
import ast
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import kernel_generation as native
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.ceiling_study import _select_task, load_task
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.domain_formulas import _expression, compile_feature, formula_inputs
from competition.forecast_pilot.masking_study import call_frontier, frontier_banks
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.regime_study import RANGE_AXES, range_split
from competition.forecast_pilot.suite_data import CARDS

logger = logging.getLogger(__name__)
PROBE_EXPERIMENT = "law_knowledge_probe_v1"
SUITE_EXPERIMENT = "feature_sampling_suite_v1"
DOMAIN_EXPERIMENT = "feature_sampling_domain_v1"
SAMPLE_SEEDS = tuple(range(1001, 1033))
PROBE_SEEDS = (17, 83)
PROBE_SAMPLING = {**native.SAMPLING, "n_predict": 512}
PROBE_SYSTEM = "You are an expert engineer. Answer accurately and concisely."
EXPRESSION_RULE = (
    "Finish with one line of the form EXPRESSION: <formula>, using only the variables {names}, numbers, "
    "+ - * / **, exp, log and sqrt."
)
PROBES = {
    "yacht": {
        "law": (
            "How does the residuary resistance per unit weight of displacement of a sailing yacht hull change as "
            "its Froude number increases from 0.125 to 0.45? Describe the shape of the curve."
        ),
        "expression": (
            "Give a simple formula for how the residuary resistance per unit weight of displacement of a sailing "
            "yacht hull scales with Froude number Fn between 0.125 and 0.45."
        ),
        "variables": ("Fn",),
        "rubric": {
            "increases": "Resistance rises as the Froude number rises.",
            "steep": (
                "The rise is strongly nonlinear: much faster than linear, such as a high power or exponential of "
                "the Froude number, or a sharp rise from wave-making resistance at higher Froude numbers."
            ),
        },
    },
    "concrete": {
        "law": (
            "How does the compressive strength of concrete depend on its water-to-cement ratio and on its age "
            "since casting? Name any classical law that applies."
        ),
        "expression": (
            "Give a simple formula for concrete compressive strength in terms of the water-to-cement ratio w and "
            "the age t in days."
        ),
        "variables": ("w", "t"),
        "rubric": {
            "ratio_lowers": "Strength falls as the water-to-cement ratio rises.",
            "abrams": "Names Abrams' law or describes strength as an exponential or inverse function of the ratio.",
            "age_concave": "Strength rises quickly at early ages and then more slowly, roughly logarithmically.",
        },
    },
    "building": {
        "law": (
            "What determines the heating load of a building through its envelope? Explain how window area, the "
            "ratio of envelope surface area to volume, and the thermal transmittance of walls, roof and windows "
            "affect it."
        ),
        "expression": (
            "Give a formula for steady-state heat loss through a building envelope in terms of the wall, roof and "
            "window areas A_wall, A_roof, A_glass, their thermal transmittances U_wall, U_roof, U_glass, and the "
            "indoor-outdoor temperature difference dT."
        ),
        "variables": ("A_wall", "A_roof", "A_glass", "U_wall", "U_roof", "U_glass", "dT"),
        "rubric": {
            "conduction": "Heat loss scales with thermal transmittance (U-value) times area times temperature difference.",
            "glazing": "Windows transmit more heat than insulated walls, so more window area raises the heating load.",
            "compactness": "A larger envelope surface relative to volume raises heat loss.",
        },
    },
}
# Each regime is where a strong model's named formulas beat what Qwen and the classical search produced.
REGIMES = {"yacht": "range", "concrete": "range", "building": "original"}
SUITE_SAMPLED = ("yacht", "building")
DOMAIN_PROMPTS = ("qwen", "qwen_demo")
PASS_K = (1, 4, 8, 16, 32)
REFERENCE_TOLERANCE = 1.1
AMPLIFIABLE_MIN = 2
GRADER_SYSTEM = "You grade an answer against a rubric. Reply with one JSON object mapping each item to true or false."


def _probe_messages(task: str, kind: str) -> list[dict]:
    """Return the probe conversation for one task and question kind."""
    spec = PROBES[task]
    text = spec[kind]
    if kind == "expression":
        text = f"{text} {EXPRESSION_RULE.format(names=', '.join(spec['variables']))}"
    return [{"role": "system", "content": PROBE_SYSTEM}, {"role": "user", "content": text}]


def build_probe_requests() -> dict:
    """Build the probe batch: each task's law and expression questions at the two earlier seeds."""
    tasks = []
    for seed in PROBE_SEEDS:
        for task in PROBES:
            for kind in ("law", "expression"):
                messages = _probe_messages(task, kind)
                tasks.append(
                    {
                        "id": f"{task}/{kind}/{seed}",
                        "kind": task,
                        "arm": kind,
                        "format": "text",
                        "seed": seed,
                        "messages": messages,
                        "messages_sha256": native._hash_object(messages),
                    }
                )
    return {
        "experiment": PROBE_EXPERIMENT,
        "checkpoint": native.CHECKPOINT,
        "runtime": native.RUNTIME,
        "sampling": PROBE_SAMPLING,
        "tasks": tasks,
    }


def _resampled(batch: dict, keep, experiment: str) -> dict:
    """Repeat each kept assignment's exact messages at every sampling seed."""
    first = {}
    for task in batch["tasks"]:
        if keep(task):
            first.setdefault((task["kind"], task["arm"]), task)
    tasks = [
        {**task, "id": f"{kind}/{arm}/{seed}", "seed": seed}
        for seed in SAMPLE_SEEDS
        for (kind, arm), task in first.items()
    ]
    return {**batch, "experiment": experiment, "tasks": tasks}


def build_suite_samples() -> dict:
    """Build 32 replies each for the yacht and heating-load task-only prompts of the ten-task screen."""
    batch = suite.build_requests("qwen", CARDS)
    return _resampled(batch, lambda t: t["kind"] in SUITE_SAMPLED, SUITE_EXPERIMENT)


def build_domain_samples() -> dict:
    """Build 32 replies each for the concrete prompt with and without the format demonstration."""
    return _resampled(
        domain.build_requests(), lambda t: t["kind"] == "concrete" and t["arm"] in DOMAIN_PROMPTS, DOMAIN_EXPERIMENT
    )


BATCHES = {
    "probe": (build_probe_requests, suite.INPUT_LIMIT),
    "suite": (build_suite_samples, suite.INPUT_LIMIT),
    "domain": (build_domain_samples, domain.TOKEN_LIMIT),
}


def parse_probe(text: str) -> dict:
    """Keep the last EXPRESSION line of a probe reply, or none."""
    found = re.findall(r"EXPRESSION:\s*(.+)", text)
    return {"expression": found[-1].strip() if found else None}


_PROBE_FUNCTIONS = {"exp": math.exp, "log": math.log, "ln": math.log, "sqrt": math.sqrt, "abs": abs}
_PROBE_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


def _normalize(expression: str) -> str:
    """Strip markup and module prefixes, and read ``^`` as a power, as a reader of the reply would."""
    text = expression.strip(" `$.")
    text = re.sub(r"\b(?:math|np|numpy)\.", "", text).replace("^", "**")
    return text.split("=")[-1].strip()


def evaluate_expression(expression: str, values: dict[str, float]) -> float:
    """Evaluate a probe expression on named values; raises ValueError on anything outside the stated grammar."""
    try:
        tree = ast.parse(_normalize(expression), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"unparsable expression {expression!r}") from exc

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _PROBE_BINARY:
            return _PROBE_BINARY[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _PROBE_FUNCTIONS:
            if len(node.args) != 1 or node.keywords:
                raise ValueError("functions take one argument")
            return float(_PROBE_FUNCTIONS[node.func.id](value(node.args[0])))
        raise ValueError(f"unsupported element {ast.dump(node)[:60]}")

    try:
        result = value(tree)
    except (ArithmeticError, TypeError) as exc:
        raise ValueError(f"expression fails to evaluate: {exc}") from exc
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("expression is not a finite real number")
    return result


def _acceleration(f, low=(0.30, 0.35), high=(0.40, 0.45)) -> float:
    """Return the ratio of the late to the early increment; it is affine-invariant, as Lasso features are."""
    early, late = f(low[1]) - f(low[0]), f(high[1]) - f(high[0])
    return late / early if early > 0 and late > 0 else float("nan")


# A response at least as steep as the fourth power of the Froude number over 0.30 to 0.45.
STEEP = _acceleration(lambda x: x**4)


def expression_passes(task: str, expression: str | None) -> bool:
    """Check numerically that a probe expression has the law's shape; an unusable expression fails."""
    if expression is None:
        return False
    try:
        if task == "yacht":
            return _acceleration(lambda x: evaluate_expression(expression, {"Fn": x})) >= STEEP
        if task == "concrete":

            def f(w, t):
                return evaluate_expression(expression, {"w": w, "t": t})

            return f(0.4, 28) > f(0.6, 28) and f(0.5, 28) > f(0.5, 7) and f(0.5, 28) > (f(0.5, 7) + f(0.5, 49)) / 2
        base = {
            "A_wall": 100.0,
            "A_roof": 50.0,
            "A_glass": 20.0,
            "U_wall": 0.5,
            "U_roof": 0.3,
            "U_glass": 2.8,
            "dT": 20.0,
        }
        f0 = evaluate_expression(expression, base)
        more_glass = evaluate_expression(expression, {**base, "A_glass": 40.0})
        worse_glass = evaluate_expression(expression, {**base, "U_glass": 5.6})
        doubled = evaluate_expression(
            expression, {**base, **{k: 2 * base[k] for k in ("A_wall", "A_roof", "A_glass")}}
        )
        return f0 > 0 and more_glass > f0 and worse_glass > f0 and abs(doubled / (2 * f0) - 1) < 0.01
    except ValueError:
        return False


def law_shaped(task: str, formula: str, frame: pd.DataFrame) -> bool | None:
    """Say whether a feature formula carries the task's law; ``None`` where no shape rule was declared."""
    try:
        tree = _expression(formula)
    except ValueError:
        return False
    if task == "yacht":
        if "froude" not in formula_inputs(formula):
            return False
        medians = frame.median(numeric_only=True)

        def f(x):
            row = pd.DataFrame([{**medians.to_dict(), "froude": x}])
            return float(compile_feature(formula, row)[0])

        try:
            ratio = _acceleration(f)
        except ValueError:
            return False
        if not math.isfinite(ratio):
            # A decreasing feature enters Lasso with a negative slope; test its mirror image.
            ratio = _acceleration(lambda x: -f(x))
        return bool(math.isfinite(ratio) and ratio >= STEEP)
    if task == "concrete":
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                sides = [formula_inputs(ast.unparse(side)) for side in (node.left, node.right)]
                if ("water" in sides[0] and "cement" in sides[1]) or ("cement" in sides[0] and "water" in sides[1]):
                    return True
        return False
    return None


def pass_at_k(n: int, c: int, k: int) -> float:
    """Return the unbiased probability that at least one of k draws from n samples, c of them correct, passes."""
    if k > n:
        raise ValueError(f"k={k} exceeds the {n} samples")
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _rows(batch: str, requests: Path, generations: Path) -> tuple[dict, dict]:
    """Return the frozen request batch and its verified first-attempt rows."""
    build = BATCHES[batch][0]
    req, checksum = domain.frozen(requests, build)
    return req, domain.verified_rows(req, checksum, json.loads(generations.read_bytes()))


def _grade(question: str, rubric: dict, answer: str) -> dict:
    """Grade one law answer against its rubric with the frontier model; a failed call grades nothing."""
    items = "\n".join(f"- {key}: {text}" for key, text in rubric.items())
    prompt = f"Question:\n{question}\n\nAnswer:\n{answer}\n\nRubric items:\n{items}\n\nReturn only the JSON object."
    reply = call_frontier([{"role": "system", "content": GRADER_SYSTEM}, {"role": "user", "content": prompt}])
    grades = None
    try:
        text = re.sub(r"^```(?:json)?|```$", "", (reply.get("result") or "").strip()).strip()
        parsed = json.loads(text)
        if set(parsed) == set(rubric) and all(isinstance(v, bool) for v in parsed.values()):
            grades = parsed
    except json.JSONDecodeError:
        logger.warning("grader reply is not JSON")
    return {"prompt": prompt, "reply": reply, "grades": grades}


def grade(requests: Path, generations: Path, output: Path) -> dict:
    """Grade every law answer and check every expression; writes the probe scorecard."""
    if output.exists():
        raise FileExistsError("A probe grading already exists; it is never regenerated in place")
    req, rows = _rows("probe", requests, generations)
    results = []
    for task_spec in req["tasks"]:
        row = rows.get(task_spec["id"])
        answer = None if row is None else row["completion"]
        task, kind = task_spec["kind"], task_spec["arm"]
        entry = {"id": task_spec["id"], "task": task, "kind": kind, "seed": task_spec["seed"], "answer": answer}
        if kind == "law":
            entry.update(_grade(PROBES[task]["law"], PROBES[task]["rubric"], answer) if answer else {"grades": None})
        else:
            expression = parse_probe(answer)["expression"] if answer else None
            entry.update(expression=expression, passes=expression_passes(task, expression))
        results.append(entry)
        logger.info("graded %s", task_spec["id"])
    summary = {}
    for task in PROBES:
        laws = [r for r in results if r["task"] == task and r["kind"] == "law"]
        expressions = [r for r in results if r["task"] == task and r["kind"] == "expression"]
        items = {key: sum(bool(r["grades"] and r["grades"][key]) for r in laws) for key in PROBES[task]["rubric"]}
        summary[task] = {
            "law_items_true": items,
            "law_answers": len(laws),
            "expressions_passing": sum(r["passes"] for r in expressions),
            "expressions": len(expressions),
            "knows": all(v == len(laws) for v in items.values()) and any(r["passes"] for r in expressions),
        }
    record = {"experiment": PROBE_EXPERIMENT, "summary": summary, "results": results}
    write_json(output, record)
    return record


def _development(task: str, suite_cache: Path, domain_cache: Path) -> DomainData:
    """Return training and validation rows in the task's regime; test rows are dropped before any fit."""
    if REGIMES[task] == "original":
        return load_task(task, suite_cache, domain_cache, include_test=False)
    data = range_split(load_task(task, suite_cache, domain_cache, include_test=True), RANGE_AXES[task])
    keep = np.asarray(data.split) != "test"
    return DomainData(
        data.features[keep], data.target[keep], np.asarray(data.split)[keep], np.asarray(data.groups)[keep]
    )


def _sample_arms(prompt: str, sets: list[list[str]]) -> dict:
    """Pack samples in pairs, the selection's unit, under arm names that keep their order."""
    return {f"{prompt}_s{i // 2 + 1:02d}": sets[i : i + 2] for i in range(0, len(sets), 2)}


def _set_score(candidates: dict, arm: str, set_id: int) -> dict:
    """Return a set's validation MSE over both bases, as a plan sees it, and whether it kept a formula."""
    options = [candidates[f"{arm}_{set_id}_{basis}"] for basis in ("raw", "full")]
    best = min(options, key=lambda c: c["validation_mse"])
    return {"validation_mse": best["validation_mse"], "active": bool(best["validation_active_formulas"]), **best}


def score_samples(task: str, sets_by_prompt: dict, references: dict, data: DomainData) -> dict:
    """Score every sampled set on validation against the classical search and the strong-model sets."""
    bank = {**references}
    for prompt, sets in sets_by_prompt.items():
        bank.update(_sample_arms(prompt, sets))
    lock = _select_task(task, data, bank)
    candidates, methods = lock["candidates"], lock["methods"]
    search = candidates[methods["search_plan"]]["validation_mse"]
    strong_sets = [
        _set_score(candidates, arm, s)["validation_mse"]
        for arm in references
        if arm in ("codex", "frontier")
        for s in (1, 2)
    ]
    reference = min(strong_sets)
    frame = data.features[np.asarray(data.split) == "train"]
    prompts = {}
    for prompt, sets in sets_by_prompt.items():
        samples = []
        for i, formulas in enumerate(sets):
            score = _set_score(candidates, f"{prompt}_s{i // 2 + 1:02d}", i % 2 + 1)
            shapes = [law_shaped(task, f, frame) for f in formulas]
            samples.append(
                {
                    "formulas": formulas,
                    "validation_mse": score["validation_mse"],
                    "active": score["active"],
                    "beats_search": score["active"] and score["validation_mse"] < search,
                    "reaches_reference": score["active"]
                    and score["validation_mse"] <= REFERENCE_TOLERANCE * reference,
                    "law_shaped": None if any(s is None for s in shapes) else any(shapes),
                }
            )
        n = len(samples)
        counts = {key: sum(bool(s[key]) for s in samples) for key in ("active", "beats_search", "reaches_reference")}
        shaped = None if any(s["law_shaped"] is None for s in samples) else sum(s["law_shaped"] for s in samples)
        prompts[prompt] = {
            "n": n,
            **counts,
            "law_shaped": shaped,
            "pass_at_k": {
                key: {k: pass_at_k(n, counts[key], k) for k in PASS_K if k <= n}
                for key in ("beats_search", "reaches_reference")
            },
            "amplifiable": counts["reaches_reference"] >= AMPLIFIABLE_MIN,
            "samples": samples,
        }
    return {
        "regime": REGIMES[task],
        "n_train": lock["n_train"],
        "n_valid": lock["n_valid"],
        "search_validation_mse": search,
        "reference_validation_mse": reference,
        "strong_champion": methods["strong_champion"],
        "strong_champion_validation_mse": candidates[methods["strong_champion"]]["validation_mse"],
        "lock_sha256": _digest(lock),
        "prompts": prompts,
    }


def _sets(rows: dict, req: dict, task: str, arm: str) -> list[list[str]]:
    """Return the parsed formula strings of every sampled reply, in seed order; a missing reply is empty."""
    out = []
    for t in req["tasks"]:
        if t["kind"] == task and t["arm"] == arm:
            row = rows.get(t["id"])
            out.append([] if row is None else domain.parse_slots(row["completion"])["strings"])
    return out


def evaluate(
    suite_cache: Path,
    domain_cache: Path,
    suite_proposals: Path,
    domain_proposals: Path,
    frontier_trace: Path,
    batches: dict[str, tuple[Path, Path]],
    output: Path,
) -> dict:
    """Score the 32-sample sets of each prompt on validation; writes the sampling scorecard."""
    suite_bank, domain_bank = read_json(suite_proposals), read_json(domain_proposals)
    frontier, _ = frontier_banks(frontier_trace)
    suite_req, suite_rows = _rows("suite", *batches["suite"])
    domain_req, domain_rows = _rows("domain", *batches["domain"])
    results = {}
    with threadpool_limits(limits=1):
        for task in SUITE_SAMPLED:
            # The original Qwen pair rides along because the selection requires a Qwen arm.
            references = {
                "codex": suite_bank[task]["codex"],
                "qwen": suite_bank[task]["qwen"],
                "frontier": frontier[task],
            }
            sets = {"qwen": _sets(suite_rows, suite_req, task, "qwen")}
            results[task] = score_samples(task, sets, references, _development(task, suite_cache, domain_cache))
            logger.info("scored %s", task)
        references = {"codex": domain_bank["concrete"]["codex"], "qwen": domain_bank["concrete"]["qwen"]}
        sets = {prompt: _sets(domain_rows, domain_req, "concrete", prompt) for prompt in DOMAIN_PROMPTS}
        results["concrete"] = score_samples(
            "concrete", sets, references, _development("concrete", suite_cache, domain_cache)
        )
    record = {
        "experiment": "feature_sampling_v1",
        "seeds": list(SAMPLE_SEEDS),
        "reference_tolerance": REFERENCE_TOLERANCE,
        "amplifiable_min": AMPLIFIABLE_MIN,
        "tasks": results,
    }
    write_json(output, record)
    return record


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--directory", type=Path, required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--directory", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--runtime", type=Path, required=True)
    grader = commands.add_parser("grade")
    grader.add_argument("--directory", type=Path, required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--directory", type=Path, required=True)
    for flag in ("--suite-cache", "--domain-cache", "--suite-proposals", "--domain-proposals", "--frontier"):
        score.add_argument(flag, type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        name: (args.directory / name / "requests.json", args.directory / name / "generations.json") for name in BATCHES
    }
    if args.command == "prepare":
        for name, (build, _) in BATCHES.items():
            domain.prepare(paths[name][0], build)
    elif args.command == "generate":
        for name, (build, limit) in BATCHES.items():
            parse = parse_probe if name == "probe" else domain.parse_slots
            domain.generate(
                paths[name][0], args.model, args.runtime, paths[name][1], build=build, input_limit=limit, parse=parse
            )
    elif args.command == "grade":
        grade(*paths["probe"], args.directory / "probe" / "grades.json")
    else:
        evaluate(
            args.suite_cache,
            args.domain_cache,
            args.suite_proposals,
            args.domain_proposals,
            args.frontier,
            {name: paths[name] for name in ("suite", "domain")},
            args.output,
        )


if __name__ == "__main__":
    main()
