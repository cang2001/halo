"""Validate atomic edits to a Lasso feature set against the original training inputs."""

import numpy as np

from competition.forecast_pilot.domain_formulas import compile_feature, formula_inputs, standardize_column


def _validate(actions, frame, arm):
    if not isinstance(actions, list) or len(actions) > 3:
        raise ValueError("Expected a JSON array of at most three actions.")
    removed, dropped, formulas, dependencies = [], set(), [], set()
    for action in actions:
        if not isinstance(action, list) or not action or not all(isinstance(item, str) for item in action):
            raise ValueError("Each action must be a JSON array of strings.")
        op = action[0]
        arities = {"add": 2} if arm == "add" else {"add": 2, "drop": 2, "replace": 3}
        if op not in arities or len(action) != arities[op]:
            raise ValueError(f"Unknown or malformed action for the {arm} arm: {op!r}.")
        if op in ("drop", "replace"):
            field = action[1]
            if field not in frame.columns or field in removed:
                raise ValueError(f"Unknown or repeatedly removed input: {field!r}.")
            removed.append(field)
            if op == "drop":
                dropped.add(field)
                continue
        expression = action[-1]
        inputs = formula_inputs(expression)
        if op == "replace" and field not in inputs:
            raise ValueError(f"The replacement must read its original input {field!r}.")
        dependencies.update(inputs)
        formulas.append(expression)
    if dropped & dependencies:
        raise ValueError(f"An explicit formula reads a dropped input: {sorted(dropped & dependencies)}.")

    prior = {}
    if formulas:
        for field in frame:
            _, z = standardize_column(frame[field].to_numpy(dtype=float), len(frame))
            if z is not None:
                prior[field] = z
    for expression in formulas:
        _, z = standardize_column(compile_feature(expression, frame), len(frame))
        if z is None:
            raise ValueError(f"Constant or no finite variation on training rows: {expression!r}.")
        for name, reference in prior.items():
            if any(np.max(np.abs(z - sign * reference)) <= 1e-8 for sign in (1, -1)):
                raise ValueError(f"Affine duplicate of {name!r} on training rows: {expression!r}.")
        prior[expression] = z
    return removed, formulas


def prepare_plan(actions, train_frame, *, arm):
    """Return executable edits, or identity and a reason when any action fails."""
    if arm not in {"add", "edit"}:
        raise ValueError(f"Unknown proposal arm: {arm!r}.")
    try:
        removed, formulas = _validate(actions, train_frame, arm)
    except ValueError as exc:
        return {"valid": False, "error": str(exc), "actions": [], "removed": [], "formulas": []}
    return {"valid": True, "error": None, "actions": actions, "removed": removed, "formulas": formulas}
