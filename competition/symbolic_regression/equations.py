"""Fit constants in complete scalar equations and score them without exposing test rows to selection."""

import ast
import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from competition.forecast_pilot.domain_formulas import compile_feature, formula_inputs, formula_key

CONSTANT_NAMES = tuple(f"c{i}" for i in range(6))
CONSTANT_BOUND = 100.0
COMPLEXITY_WEIGHT = 0.001
VARIANCE_FLOOR = 1e-12
MAX_NFEV = 200
FIT_SEED = 0


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def parse_completion(text: str) -> str:
    """Read exactly one expression object, optionally fenced as JSON; reject prose and invalid scalar syntax."""
    if not isinstance(text, str):
        raise ValueError("A completion must be text.")
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
        if match is None:
            raise ValueError("Expected one complete JSON code fence.")
        text = match.group(1)
    try:
        payload = json.loads(text, object_pairs_hook=_json_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Expected one JSON object containing only expression.") from exc
    if not isinstance(payload, dict) or set(payload) != {"expression"}:
        raise ValueError("Expected one JSON object containing only expression.")
    expression = payload["expression"]
    formula_key(expression)
    return expression.strip()


def _task_arrays(task):
    x = np.asarray(task["X"], dtype=float)
    y = np.asarray(task["y"], dtype=float)
    split = np.asarray(task["split"])
    aliases = list(task["metadata"]["feature_aliases"])
    if x.ndim != 2 or y.shape != (len(x),) or split.shape != y.shape:
        raise ValueError("Task X, y and split must have matching row counts and scalar targets.")
    if aliases != [f"x{i}" for i in range(x.shape[1])]:
        raise ValueError("feature_aliases must name X columns x0, x1, ... in order.")
    if not np.isin(split, ("train", "valid", "test")).all():
        raise ValueError("Task split values must be train, valid or test.")
    return x, y, split, aliases


def _split_data(x, y, splits, aliases, split):
    rows = splits == split
    if not rows.any():
        raise ValueError(f"Task has no {split} rows.")
    frame = pd.DataFrame(x[rows], columns=aliases)
    target = y[rows]
    if not np.isfinite(frame.to_numpy()).all() or not np.isfinite(target).all():
        raise ValueError(f"Task {split} rows must have finite inputs and targets.")
    return frame, target


def _prediction(expression, frame, constants):
    values = compile_feature(expression, frame.assign(**constants))
    if not np.isfinite(values).all():
        raise ValueError("Equation produced nonfinite predictions.")
    return values


def _metrics(prediction, target, denominator):
    with np.errstate(over="ignore", invalid="ignore"):
        mse = float(np.mean(np.square(prediction - target)))
        nmse = mse / denominator
    if not np.isfinite(mse) or not np.isfinite(nmse):
        raise ValueError("Equation produced nonfinite squared error.")
    return {"mse": mse, "nmse": nmse, "n_rows": len(target)}


def _complexity(expression):
    tree = ast.parse(expression, mode="eval").body
    functions = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return sum(isinstance(node, ast.expr) and node not in functions for node in ast.walk(tree))


def _fit_constants(expression, frame, target, names):
    if not names:
        _prediction(expression, frame, {})
        return {}, {"optimizer_success": None, "starts_succeeded": 0, "nfev": 0}

    def residual(values):
        constants = dict(zip(names, values, strict=True))
        with np.errstate(over="ignore", invalid="ignore"):
            errors = _prediction(expression, frame, constants) - target
        if not np.isfinite(errors).all():
            raise ValueError("Equation produced nonfinite fitting residuals.")
        return errors

    rng = np.random.default_rng(FIT_SEED)
    starts = [np.zeros(len(names)), np.ones(len(names)), -np.ones(len(names)), *rng.normal(0, 3, (2, len(names)))]
    best, best_mse, succeeded = None, float("inf"), 0
    for start in starts:
        try:
            fit = least_squares(residual, start, bounds=(-CONSTANT_BOUND, CONSTANT_BOUND), max_nfev=MAX_NFEV)
            mse = _metrics(fit.fun, np.zeros_like(target), 1.0)["mse"]
        except (ValueError, FloatingPointError, OverflowError):
            continue
        succeeded += 1
        if mse < best_mse:
            best, best_mse = fit, mse
    if best is None:
        raise ValueError("No constant-fitting start produced finite predictions.")
    constants = {name: float(value) for name, value in zip(names, best.x, strict=True)}
    return constants, {
        "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "starts_succeeded": succeeded,
        "nfev": int(best.nfev),
    }


def fit_expression(expression: str, task: dict) -> dict:
    """Fit c0..c5 on train rows; score validation with max(0, 1/(1+NMSE) - 0.001*node_count).

    NMSE uses training-target variance, floored at 1e-12. Invalid equations receive reward 0; malformed tasks raise.
    Test values are neither evaluated nor included in the returned selection record.
    """
    x, y, split, aliases = _task_arrays(task)
    train_frame, train_target = _split_data(x, y, split, aliases, "train")
    valid_frame, valid_target = _split_data(x, y, split, aliases, "valid")
    denominator = max(float(np.var(train_target)), VARIANCE_FLOOR)
    if not np.isfinite(denominator):
        raise ValueError("Training-target variance must be finite.")
    result = {
        "valid": False,
        "status": "invalid",
        "expression": expression,
        "structural_key": None,
        "constants": {},
        "complexity": None,
        "train_nmse": None,
        "valid_nmse": None,
        "reward": 0.0,
        "feature_aliases": aliases,
        "variance_denominator": denominator,
    }
    try:
        key = formula_key(expression)
        expression = expression.strip()
        inputs = formula_inputs(expression)
        unknown = inputs - set(aliases) - set(CONSTANT_NAMES)
        if unknown:
            raise ValueError(f"Unknown equation inputs: {sorted(unknown)}.")
        names = [name for name in CONSTANT_NAMES if name in inputs]
        complexity = _complexity(expression)
        result.update(expression=expression, structural_key=key, complexity=complexity)
        constants, optimizer = _fit_constants(expression, train_frame, train_target, names)
        train = _metrics(_prediction(expression, train_frame, constants), train_target, denominator)
        valid = _metrics(_prediction(expression, valid_frame, constants), valid_target, denominator)
    except (ValueError, SyntaxError, RecursionError, FloatingPointError, OverflowError) as exc:
        return {**result, "error": str(exc)}
    return {
        **result,
        **optimizer,
        "valid": True,
        "status": "fitted" if names else "evaluated",
        "constants": constants,
        "train_nmse": train["nmse"],
        "valid_nmse": valid["nmse"],
        "reward": max(0.0, 1.0 / (1.0 + valid["nmse"]) - COMPLEXITY_WEIGHT * complexity),
    }


def evaluate_expression(fit: dict, task: dict, split: str = "test") -> dict:
    """Evaluate a fitted equation on one explicit split without refitting; return errors and normalized predictions."""
    if not fit["valid"]:
        raise ValueError("Cannot evaluate an invalid fitted equation.")
    if split not in ("train", "valid", "test"):
        raise ValueError("Evaluation split must be train, valid or test.")
    x, y, splits, aliases = _task_arrays(task)
    if aliases != fit["feature_aliases"]:
        raise ValueError("Evaluation inputs differ from the fitted equation's inputs.")
    frame, target = _split_data(x, y, splits, aliases, split)
    prediction = _prediction(fit["expression"], frame, fit["constants"])
    metrics = _metrics(prediction, target, fit["variance_denominator"])
    return {**metrics, "split": split, "predictions": prediction.tolist()}
