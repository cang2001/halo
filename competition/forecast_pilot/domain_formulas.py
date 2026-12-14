"""Parse and evaluate bounded scalar formulas on named numeric predictors."""

import ast
import math
from functools import lru_cache

import numpy as np
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _divide(left, right):
    denominator = np.maximum(np.abs(right), 1e-6)
    return np.divide(left, np.where(np.less(right, 0), -denominator, denominator))


def _positive(x):
    return np.maximum(x, 0)


def _log(x):
    return np.log(np.maximum(x, 1e-6))


def _sqrt(x):
    return np.sqrt(_positive(x))


def _exp(x):
    return np.exp(np.clip(x, -30, 30))


_FUNCTIONS = {
    "sq": np.square,
    "pos": _positive,
    "abs": np.abs,
    "log": _log,
    "sqrt": _sqrt,
    "exp": _exp,
    "sin": np.sin,
    "cos": np.cos,
}
_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: _divide}


def _check(node, depth, count):
    if depth > 12 or count >= 63:
        raise ValueError("A scalar formula exceeds its depth or node budget.")
    count += 1
    if isinstance(node, ast.Name) and node.id.isascii():
        return count
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 10_000:
        return count
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        count = _check(node.left, depth + 1, count)
        return _check(node.right, depth + 1, count)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
        return _check(node.operand, depth + 1, count)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
        and not node.keywords
    ):
        return _check(node.args[0], depth + 1, count)
    raise ValueError("Expected named inputs, bounded numbers, arithmetic, or a supported scalar function.")


@lru_cache(maxsize=512)
def _parsed(text):
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid scalar expression.") from exc
    _check(tree, 1, 0)
    return tree


def _expression(formula):
    if not isinstance(formula, str) or not 1 <= len(formula) <= 512 or not formula.isascii():
        raise ValueError("Expected a scalar formula of up to 512 ASCII characters.")
    text = formula.strip()
    if not text or "#" in text or "\n" in text or "\r" in text or "\\" in text:
        raise ValueError("Expected one expression on one line.")
    return _parsed(text)


def formula_key(formula):
    """Return a structural key that ignores redundant parentheses and spacing."""
    return ast.dump(_expression(formula), annotate_fields=False)


def formula_inputs(formula):
    """Return raw column identifiers, excluding function names."""
    tree = _expression(formula)
    functions = {call.func for call in ast.walk(tree) if isinstance(call, ast.Call)}
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node not in functions}


def standardize_column(values, n):
    """Scale by training magnitude and return the imputed training z-scores for duplicate checks."""
    values = np.asarray(values, dtype=float)
    observed = values[:n][np.isfinite(values[:n])]
    magnitude = float(np.max(np.abs(observed))) if len(observed) else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        values = values / (magnitude or 1.0)
    values = np.where(np.isfinite(values), values, np.nan)
    if len(observed):
        tr = values[:n]
        tr = np.where(np.isnan(tr), np.nanmedian(tr), tr)
        if np.ptp(tr) > 0 and tr.std() > 0:
            return values, (tr - tr.mean()) / tr.std()
    return values, None


def _value(node, frame):
    if isinstance(node, ast.Name):
        if node.id not in frame.columns:
            raise ValueError(f"Unknown numeric input {node.id!r}.")
        series = frame[node.id]
        if not is_numeric_dtype(series.dtype) or is_complex_dtype(series.dtype) or is_bool_dtype(series.dtype):
            raise ValueError(f"Expected a real numeric input for {node.id!r}.")
        return series.to_numpy(dtype=float, na_value=math.nan)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _value(node.operand, frame)
        return np.negative(value) if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_value(node.left, frame), _value(node.right, frame))
    return _FUNCTIONS[node.func.id](_value(node.args[0], frame))


def compile_feature(formula, frame):
    """Evaluate one formula row by row. Nonfinite results are missing for train-fitted imputation."""
    if not frame.columns.is_unique:
        raise ValueError("Scalar formulas require distinct column names.")
    tree = _expression(formula)
    with np.errstate(all="ignore"):
        values = np.broadcast_to(_value(tree, frame), (len(frame),))
        return np.where(np.isfinite(values), values, np.nan)
