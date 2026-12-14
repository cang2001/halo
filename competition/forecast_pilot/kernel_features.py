"""Parse and fit v2 scalar signals and positive-semidefinite kernel features.

Signals use physical units until their final coordinate is median-imputed, centered and divided
by its training population standard deviation. An entirely missing coordinate uses a zero median
and center. A constant uses a unit scale. RBF leaves use squared Euclidean distance divided by
twice the squared bandwidth. Laplace leaves use Manhattan distance divided by bandwidth.
Both exponentiate the negative distance. A composed kernel evaluates both leaves at the same landmark.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _names(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Supply a collection of allowed input names.")
    try:
        names = tuple(values)
    except TypeError as exc:
        raise ValueError("Supply a collection of allowed input names.") from exc
    if not names or not all(isinstance(n, str) and n.strip() for n in names) or len(names) != len(set(names)):
        raise ValueError("Expected distinct nonempty string input names.")
    return names


def _number(x):
    if type(x) not in (int, float):
        raise ValueError("Expected a finite JSON number.")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("Expected a finite JSON number.") from exc
    if not math.isfinite(value):
        raise ValueError("Expected a finite JSON number.")
    return value


def _op(node):
    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        raise ValueError("Expected an operator array.")
    return node[0]


def _signal(node, allowed, depth=0):
    if isinstance(node, str):
        if node not in allowed:
            raise ValueError(f"Unknown or unavailable input {node!r}.")
        return node
    op = _op(node)
    if depth >= 3:
        raise ValueError("A signal can contain at most three nested operations.")
    if op == "fir" and len(node) == 3:
        if not isinstance(node[1], str) or node[1] not in allowed:
            raise ValueError("FIR requires an allowed raw input column.")
        if not isinstance(node[2], list) or not 1 <= len(node[2]) <= 7:
            raise ValueError("FIR requires one to seven weights, starting with today's weight.")
        weights = tuple(_number(w) for w in node[2])
        if max(map(abs, weights)) > 8 or not any(weights):
            raise ValueError("FIR weights must have magnitude at most eight and include a nonzero weight.")
        return op, node[1], weights
    if (op == "abs" and len(node) == 2) or (op in ("add", "sub", "mul") and len(node) == 3):
        return (op, *(_signal(arg, allowed, depth + 1) for arg in node[1:]))
    raise ValueError(f"Unknown signal operation or incorrect argument count for {op!r}.")


def _kernel(node, allowed, leaf_only=False):
    op = _op(node)
    if op in ("rbf", "laplace") and len(node) == 3:
        if not isinstance(node[1], list) or not 1 <= len(node[1]) <= 3:
            raise ValueError("A kernel leaf requires one to three distinct signal coordinates.")
        coordinates = tuple(_signal(arg, allowed) for arg in node[1])
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("A kernel leaf contains a repeated coordinate.")
        bandwidth = _number(node[2])
        if not 0.25 <= bandwidth <= 4.0:
            raise ValueError("Kernel bandwidth must be between 0.25 and 4 inclusive.")
        return op, coordinates, bandwidth
    if not leaf_only and op in ("sum", "product") and len(node) == 3:
        return op, _kernel(node[1], allowed, True), _kernel(node[2], allowed, True)
    raise ValueError("Expected a kernel leaf or one composition of two leaves.")


def _spec(node, allowed):
    op = _op(node)
    if op == "value" and len(node) == 2:
        return op, _signal(node[1], allowed)
    if op == "kernel" and len(node) == 3 and type(node[2]) is int and node[2] in (25, 50, 75):
        return op, _kernel(node[1], allowed), node[2]
    raise ValueError("Expected an expanded value or kernel feature with its declared arguments and quartile.")


def _unique(specs):
    if not specs or len(set(specs)) != len(specs):
        raise ValueError("The expanded features must be nonempty and distinct.")
    return tuple(specs)


def _lists(value):
    return [_lists(x) for x in value] if isinstance(value, tuple) else value


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        out[key] = value
    return out


def _invalid_constant(text):
    raise ValueError(f"Nonfinite JSON constant {text!r}.")


def parse_program(text, arm, library, input_names):
    """Return three expanded JSON feature specs. Selection requires references; construction also accepts literals."""
    if arm not in ("selection", "construction"):
        raise ValueError("Expected the selection or construction arm.")
    allowed = frozenset(_names(input_names))
    if not isinstance(library, Mapping) or any(not isinstance(k, str) or not k.strip() for k in library):
        raise ValueError("Expected a library mapping string IDs to expanded features.")
    if not isinstance(text, str):
        raise ValueError("Expected a JSON proposal string.")
    try:
        obj = json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_constant)
    except RecursionError as exc:
        raise ValueError("Proposal exceeds the JSON nesting limit.") from exc
    if (
        not isinstance(obj, dict)
        or set(obj) != {"version", "features"}
        or type(obj["version"]) is not int
        or obj["version"] != 2
    ):
        raise ValueError("The proposal requires exactly version 2 and features.")
    if not isinstance(obj["features"], list) or len(obj["features"]) != 3:
        raise ValueError("A proposal must contain exactly three features.")
    catalog = {key: _spec(value, allowed) for key, value in library.items()}
    expanded = []
    for node in obj["features"]:
        if _op(node) == "ref":
            if len(node) != 2 or not isinstance(node[1], str) or node[1] not in catalog:
                raise ValueError("Expected a reference to a declared library ID.")
            expanded.append(catalog[node[1]])
        elif arm == "construction":
            expanded.append(_spec(node, allowed))
        else:
            raise ValueError("The selection arm accepts library references only.")
    return _lists(_unique(expanded))


def _coordinates(spec):
    if spec[0] == "value":
        return (spec[1],)
    kernel = spec[1]
    if kernel[0] in ("rbf", "laplace"):
        return kernel[1]
    return tuple(dict.fromkeys((*kernel[1][1], *kernel[2][1])))


def _frame(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Supply a DataFrame with unique predictor columns.")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Input rows must have a unique, increasing chronological index.")


def _mask(train_mask, frame):
    if isinstance(train_mask, pd.Series):
        if not train_mask.index.equals(frame.index) or not is_bool_dtype(train_mask.dtype) or train_mask.isna().any():
            raise ValueError("The training mask must be Boolean and aligned to every row.")
        train_mask = train_mask.to_numpy(dtype=bool)
    mask = np.asarray(train_mask)
    if mask.dtype != np.bool_ or mask.shape != (len(frame),) or not mask.any():
        raise ValueError("A nonempty Boolean training mask must align to every row.")
    return mask


def _signals(frame, coordinates):
    cache = {}

    def evaluate(signal):
        if signal in cache:
            return cache[signal]
        if isinstance(signal, str):
            if signal not in frame:
                raise ValueError(f"Missing predictor {signal!r}.")
            dtype = frame[signal].dtype
            if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
                raise ValueError(f"Predictor {signal!r} must contain real numbers.")
            values = frame[signal].to_numpy(dtype=float, na_value=np.nan)
        elif signal[0] == "fir":
            source, weights = evaluate(signal[1]), signal[2]
            values = np.zeros(len(frame))
            for lag, weight in enumerate(weights):
                if weight:
                    values[:lag] = np.nan
                    values[lag:] += weight * (source[:-lag] if lag else source)
        elif signal[0] == "abs":
            values = np.abs(evaluate(signal[1]))
        else:
            fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[signal[0]]
            values = fn(evaluate(signal[1]), evaluate(signal[2]))
        if np.isinf(values).any():
            raise ValueError("A signal contains an infinite value.")
        cache[signal] = values
        return values

    with np.errstate(over="ignore", invalid="ignore"):
        return {s: evaluate(s) for s in coordinates}


@dataclass(frozen=True)
class _Scale:
    median: float
    mean: float
    scale: float

    @classmethod
    def fit(cls, values):
        observed = values[~np.isnan(values)]
        if not len(observed):
            return cls(0.0, 0.0, 1.0)
        if (observed == observed[0]).all():
            return cls(float(observed[0]), float(observed[0]), 1.0)
        median = float(np.median(observed))
        filled = np.where(np.isnan(values), median, values)
        mean, scale = float(filled.mean()), float(filled.std())
        if not np.isfinite([median, mean, scale]).all() or scale <= 0:
            raise ValueError("Cannot fit a finite coordinate scale.")
        return cls(median, mean, scale)

    def apply(self, values):
        scaled = (np.where(np.isnan(values), self.median, values) - self.mean) / self.scale
        if not np.isfinite(scaled).all():
            raise ValueError("Standardized coordinates must be finite.")
        return scaled


@dataclass(frozen=True)
class _Anchor:
    position: int
    index_label: str
    values: tuple[float, ...]


def _kernel_column(kernel, scaled, landmark):
    op, left, right = kernel
    if op in ("sum", "product"):
        a, b = _kernel_column(left, scaled, landmark), _kernel_column(right, scaled, landmark)
        return a + b if op == "sum" else a * b
    # Scaling before squaring avoids unnecessary overflow for large coordinates. exp(-inf) is zero.
    with np.errstate(over="ignore", under="ignore"):
        distances = [(scaled[s] - landmark[s]) / right for s in left]
        if op == "rbf":
            return np.exp(-0.5 * sum(d * d for d in distances))
        return np.exp(-sum(np.abs(d) for d in distances))


@dataclass(frozen=True)
class FittedProgram:
    """Fixed coordinates and landmarks. Transform a full ordered frame including the preceding six rows for FIR history."""

    _specs: tuple
    _names: tuple
    _scales: dict
    _anchors: tuple

    def transform(self, frame):
        """Return feature_1 through feature_N. FIR uses preceding supplied observations, with unavailable lags missing."""
        _frame(frame)
        raw = _signals(frame, self._scales)
        scaled = {s: scale.apply(raw[s]) for s, scale in self._scales.items()}
        columns = {}
        for i, (spec, anchor) in enumerate(zip(self._specs, self._anchors, strict=True), start=1):
            if spec[0] == "value":
                values = scaled[spec[1]]
            else:
                landmark = dict(zip(_coordinates(spec), anchor.values, strict=True))
                values = _kernel_column(spec[1], scaled, landmark)
            columns[f"feature_{i}"] = values
        return pd.DataFrame(columns, index=frame.index)

    def to_dict(self):
        """Export JSON-safe scale statistics and each kernel's training-row position, label and coordinate values."""
        coordinates = [
            {"signal": _lists(s), "median": v.median, "mean": v.mean, "scale": v.scale}
            for s, v in self._scales.items()
        ]
        anchors = [
            None if a is None else {"position": a.position, "index_label": a.index_label, "values": list(a.values)}
            for a in self._anchors
        ]
        return {
            "version": 2,
            "input_names": list(self._names),
            "features": _lists(self._specs),
            "coordinates": coordinates,
            "anchors": anchors,
        }

    @classmethod
    def from_dict(cls, state):
        """Restore exported state, checking the coordinate layout against the expanded feature specifications."""
        if (
            not isinstance(state, dict)
            or set(state) != {"version", "input_names", "features", "coordinates", "anchors"}
            or type(state["version"]) is not int
            or state["version"] != 2
        ):
            raise ValueError("Invalid fitted program state.")
        names = _names(state["input_names"])
        if not all(isinstance(state[k], list) for k in ("features", "coordinates", "anchors")):
            raise ValueError("Invalid fitted feature or parameter list.")
        allowed = frozenset(names)
        specs = _unique([_spec(s, allowed) for s in state["features"]])
        signals = dict.fromkeys(s for spec in specs for s in _coordinates(spec))
        scales = {}
        for signal, entry in zip(signals, state["coordinates"], strict=True):
            if (
                not isinstance(entry, dict)
                or set(entry) != {"signal", "median", "mean", "scale"}
                or _signal(entry["signal"], allowed) != signal
            ):
                raise ValueError("Stored coordinate does not match the feature layout.")
            scale = _Scale(*(_number(entry[k]) for k in ("median", "mean", "scale")))
            if scale.scale <= 0:
                raise ValueError("Stored coordinate scale must be positive.")
            scales[signal] = scale
        anchors = []
        for spec, entry in zip(specs, state["anchors"], strict=True):
            if spec[0] == "value" and entry is None:
                anchors.append(None)
            elif (
                spec[0] == "kernel"
                and isinstance(entry, dict)
                and set(entry) == {"position", "index_label", "values"}
                and type(entry["position"]) is int
                and entry["position"] >= 0
                and isinstance(entry["index_label"], str)
                and isinstance(entry["values"], list)
                and len(entry["values"]) == len(_coordinates(spec))
            ):
                anchors.append(
                    _Anchor(entry["position"], entry["index_label"], tuple(_number(v) for v in entry["values"]))
                )
            else:
                raise ValueError("Invalid stored anchor or coordinate count.")
        return cls(specs, names, scales, tuple(anchors))


def fit_program(expanded_specs, frame, train_mask, *, input_names=None):
    """Fit any nonempty bank on masked training rows. Pass only predictors, or supply an explicit input-name allowlist."""
    _frame(frame)
    names = _names(frame.columns if input_names is None else input_names)
    allowed = frozenset(names)
    if not allowed <= set(frame.columns):
        raise ValueError("Allowed names must refer to existing predictor columns.")
    if not isinstance(expanded_specs, (list, tuple)):
        raise ValueError("Supply a sequence of expanded JSON feature specs.")
    specs = _unique([_spec(node, allowed) for node in expanded_specs])
    positions = np.flatnonzero(_mask(train_mask, frame))
    signals = dict.fromkeys(s for spec in specs for s in _coordinates(spec))
    # Earlier unselected observations may supply causal lags. Later rows never enter fitting.
    raw = _signals(frame.iloc[: positions[-1] + 1], signals)
    training = {s: values[positions] for s, values in raw.items()}
    scales = {s: _Scale.fit(values) for s, values in training.items()}
    scaled = {s: scales[s].apply(values) for s, values in training.items()}
    anchors = []
    for spec in specs:
        if spec[0] == "value":
            anchors.append(None)
            continue
        coords = _coordinates(spec)
        # Positive standardization preserves rank mathematically. Sort before rounding can collapse distinct values.
        first = training[coords[0]]
        ordered_values = np.where(np.isnan(first), scales[coords[0]].median, first)
        order = np.argsort(ordered_values, kind="stable")
        rank = (len(order) - 1) * spec[2] // 100
        row = order[rank]
        pos = int(positions[row])
        anchors.append(_Anchor(pos, str(frame.index[pos]), tuple(float(scaled[s][row]) for s in coords)))
    return FittedProgram(specs, names, scales, tuple(anchors))
