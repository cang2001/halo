"""Decode infix or typed feature proposals and validate them on synthetic inputs."""

import ast
import json
import re

import numpy as np
import pandas as pd

from competition.forecast_pilot.pilot import FEATURE_LIMIT, parse_features
from competition.forecast_pilot.sources import formula

TYPED_RULES = (
    'Return one JSON object with a "features" list of one or two features. Give each a distinct short snake_case '
    "name, a formula, and a brief rationale explaining why it may help this forecast. Write the formula as a "
    'JSON expression. The input leaves are "r", "market", and, when the lookup succeeded, "ext". A numeric leaf '
    "is a finite number of magnitude at most 1000000. Names in the diagnostics describe the fitted model and "
    "cannot be used as input leaves. Put an operator first in each array. add, sub, mul and div take two "
    "expressions in left-to-right order. pos, neg, abs and logabs take one. logabs(x) means log(abs(x)+1e-12). "
    "lag, mean, std, min, max and zscore take a series expression and a literal integer from 1 to 120. "
    "lag reads that many sessions back. The other windows end today and std uses the population denominator. "
    'For example, ["lag","r",2] reads the return two sessions ago. You can nest these arrays.'
)

_ARITHMETIC = {"add": ast.Add, "sub": ast.Sub, "mul": ast.Mult, "div": ast.Div}
_SIGNS = {"pos": ast.UAdd, "neg": ast.USub}
_WINDOWS = frozenset({"lag", "mean", "std", "min", "max", "zscore"})
_MIN_OBSERVATIONS = 100
_PROBE_LENGTH = 2500  # The evaluator's 80 AST nodes admit at most 19 nested 120-session lags.


def _compile_typed(tree: object) -> str:
    count = 0

    def visit(node: object) -> ast.expr:
        nonlocal count
        count += 1
        if count > 80:
            raise ValueError("Formula exceeds the expression node limit")
        if isinstance(node, str):
            if node not in {"r", "market", "ext"}:
                raise ValueError("A typed input leaf must be r, market or an available ext")
            return ast.Name(id=node, ctx=ast.Load())
        if type(node) in {int, float} and abs(node) <= 1_000_000:
            return ast.Constant(value=node)
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            raise ValueError("Expected a named input, finite numeric literal or operator array")
        op = node[0]
        if op in _ARITHMETIC and len(node) == 3:
            return ast.BinOp(left=visit(node[1]), op=_ARITHMETIC[op](), right=visit(node[2]))
        if op in _SIGNS and len(node) == 2:
            return ast.UnaryOp(op=_SIGNS[op](), operand=visit(node[1]))
        if op in {"abs", "logabs"} and len(node) == 2:
            args = [visit(node[1])]
        elif op in _WINDOWS and len(node) == 3:
            if type(node[2]) is not int or not 1 <= node[2] <= 120:
                raise ValueError(f"{op} requires a literal integer window from 1 to 120")
            args = [visit(node[1]), ast.Constant(value=node[2])]
        else:
            raise ValueError("Unknown typed operator or incorrect argument count")
        return ast.Call(func=ast.Name(id=op, ctx=ast.Load()), args=args, keywords=[])

    # Only numbers and approved names reach the unparser, so whitespace has no semantic role.
    return ast.unparse(visit(tree)).replace(" ", "")


def normalize_proposal(completion: str, interface: str) -> list[dict[str, str]]:
    """Decode one or two named features to the original infix schema, accepting a single JSON fence."""
    if interface not in {"infix", "typed"}:
        raise ValueError("Expected interface infix or typed")
    if not isinstance(completion, str):
        raise ValueError("Missing model completion")
    try:
        if interface == "typed":
            answer = completion.strip()
            fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.DOTALL | re.IGNORECASE)
            body = json.loads(fence.group(1) if fence else answer)
            rows = body.get("features") if isinstance(body, dict) else None
            if isinstance(rows, list) and 1 <= len(rows) <= FEATURE_LIMIT:
                for row in rows:
                    if isinstance(row, dict) and "formula" in row:
                        row["formula"] = _compile_typed(row["formula"])
            completion = json.dumps(body)
        rows = parse_features(completion)
    except RecursionError as exc:
        raise ValueError("Proposal exceeds the nesting limit") from exc
    return [{key: row[key] for key in ("name", "formula", "rationale")} for row in rows]


def check_proposal(completion: str, interface: str, has_external: bool) -> dict:
    """Require 100 finite probe values and at least two distinct values for each expression."""
    try:
        rows = normalize_proposal(completion, interface)
        rng = np.random.default_rng(31)
        inputs = {
            "r": pd.Series(rng.normal(0, 0.018, _PROBE_LENGTH)),
            "market": pd.Series(rng.normal(0, 0.01, _PROBE_LENGTH)),
        }
        if has_external:
            inputs["ext"] = pd.Series(rng.lognormal(3, 0.2, _PROBE_LENGTH))
        for row in rows:
            values = formula(row["formula"], inputs).dropna()
            if len(values) < _MIN_OBSERVATIONS or values.nunique() < 2:
                raise ValueError(f"{row['name']} requires 100 finite observations and a varying value on the probe")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        return {"valid": False, "error": str(exc), "features": []}
    return {"valid": True, "error": None, "features": rows}
