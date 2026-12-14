"""Freeze 24 hourly Belgian price Lasso fits on 2012–13 and apply them to 2014."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import lars_path_gram, lasso_path
from threadpoolctl import threadpool_limits

ALPHA_RATIOS = (1.0, 0.30, 0.12, 0.06, 0.03, 0.015, 0.0075, 0.003, 0.001)
CANDIDATES = ("price_spikes", "french_balance", "german_renewables", "net_ramps", "price_coupling")
AUGMENTED = ("classical", *CANDIDATES)
PRICES = ("be_price", "fr_price")
FORECASTS = ("fr_load", "fr_generation", "de_renewables")
SOURCES = (*PRICES, *FORECASTS)
HISTORY_START = pd.Timestamp("2012-01-16")
TRAIN_START = pd.Timestamp("2012-01-23")
TEST_START = pd.Timestamp("2014-01-01")
TEST_STOP = pd.Timestamp("2015-01-01")
QUARTERS = pd.date_range("2013-01-01", TEST_START, freq="QS")
SCHEMA = "belgian_hourly_lasso_v1"


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _numeric(frame):
    values = frame.to_numpy(dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def _lag(values, days):
    if not days:
        return values
    shifted = np.empty_like(values)
    shifted[:days] = np.nan
    shifted[days:] = values[:-days]
    return shifted


@dataclass
class _Basis:
    names: list[str]
    values: np.ndarray  # delivery date × (1 shared design or 24 distinct hourly designs) × columns

    def hour(self, hour):
        return self.values[:, 0 if self.values.shape[1] == 1 else hour, :]


def _bases(dates, series):
    n = len(dates)
    weekday = np.eye(7)[dates.dayofweek]
    week_names = [f"weekday_{i}" for i in range(7)]
    previous = _lag(series["be_price"], 1)
    compact = {f"{key}_d{d}": _lag(series[key], d) for key in PRICES for d in (1, 2, 7)}
    compact["be_previous_min"] = np.broadcast_to(previous.min(axis=1)[:, None], (n, 24))
    compact["be_previous_max"] = np.broadcast_to(previous.max(axis=1)[:, None], (n, 24))
    compact.update({f"{key}_d{d}": _lag(series[key], d) for key in FORECASTS for d in (0, 1, 7)})
    compact_x = np.concatenate(
        [np.stack(list(compact.values()), axis=2), np.broadcast_to(weekday[:, None, :], (n, 24, 7))], axis=2
    )
    wide = [(f"{key}_d{d}", _lag(series[key], d)) for key in PRICES for d in (1, 2, 3, 7)]
    wide += [(f"{key}_d{d}", _lag(series[key], d)) for key in FORECASTS for d in (0, 1, 7)]
    wide_names = [f"{name}_h{h:02d}" for name, _ in wide for h in range(24)]
    wide_x = np.column_stack([*(x for _, x in wide), weekday])
    start = dates.get_loc(TRAIN_START)
    return {
        "compact": _Basis([*compact, *week_names], compact_x[start:]),
        "wide": _Basis([*wide_names, *week_names], wide_x[start:, None, :]),
    }


@dataclass
class _Data:
    dates: pd.DatetimeIndex
    target: np.ndarray
    previous_week: np.ndarray
    bases: dict
    extras: dict
    names: dict
    training_sha256: str


def _data(panel, features, stop):
    index = panel.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Expected a consecutive, timezone-naive 24-slot benchmark clock.")
    required = pd.date_range(HISTORY_START, stop, freq="h", inclusive="left")
    active = index[(index >= HISTORY_START) & (index < stop)]
    if not active.equals(required) or not panel.columns.is_unique or not set(SOURCES) <= set(panel.columns):
        raise ValueError("The expected price and operator series must cover every required benchmark hour.")
    if set(features) != {"control", *AUGMENTED} or tuple(k for k in features if k in CANDIDATES) != CANDIDATES:
        raise ValueError("Supply the empty control, classical bank and five candidates in their frozen order.")
    raw = _numeric(panel.loc[active, list(SOURCES)])
    dates = active[::24]
    series = {key: raw[:, i].reshape(-1, 24) for i, key in enumerate(SOURCES)}
    if not np.isfinite(series["be_price"]).all():
        raise ValueError("Every BE price is required for the target, previous-day extrema and weekly comparator.")
    holdout = required.searchsorted(TEST_START)
    hash_ = hashlib.sha256(np.ascontiguousarray(raw[:holdout], dtype="<f8").tobytes())
    start = dates.get_loc(TRAIN_START)
    extras, names = {}, {}
    for key in ("control", *AUGMENTED):
        frame = features[key]
        if not isinstance(frame, pd.DataFrame) or not frame.index.equals(index) or not frame.columns.is_unique:
            raise ValueError(f"Feature bank {key} must have unique columns and match the full benchmark index.")
        if len(frame.columns) != (0 if key == "control" else 3) or not all(
            isinstance(x, str) and x for x in frame.columns
        ):
            raise ValueError(f"Unexpected number or names of columns in bank {key}.")
        names[key] = list(frame.columns)
        if key == "control":
            continue
        values = _numeric(frame.loc[active])
        hash_.update(_digest([key, names[key]]).encode())
        hash_.update(np.ascontiguousarray(values[:holdout], dtype="<f8").tobytes())
        extras[key] = values.reshape(-1, 24, 3)[start:]
    return _Data(
        dates[start:],
        series["be_price"][start:],
        _lag(series["be_price"], 7)[start:],
        _bases(dates, series),
        extras,
        names,
        hash_.hexdigest(),
    )


def _folds(dates):
    return [
        (int(dates.searchsorted(lo)), int(dates.searchsorted(hi)))
        for lo, hi in zip(QUARTERS[:-1], QUARTERS[1:], strict=True)
    ]


@dataclass
class _Scaled:
    train: np.ndarray
    valid: np.ndarray
    gram: np.ndarray
    median: np.ndarray
    center: np.ndarray
    scale: np.ndarray


def _scale(x, n):
    fit = x[:n]
    if np.isnan(fit).any():
        observed = (~np.isnan(fit)).any(axis=0)
        med = np.zeros(fit.shape[1])
        med[observed] = np.nanmedian(fit[:, observed], axis=0)
    else:
        med = np.median(fit, axis=0)
    filled = np.where(np.isnan(x), med, x)
    train = filled[:n]
    center, scale = train.mean(axis=0), train.std(axis=0)
    constant = np.ptp(train, axis=0) == 0
    center[constant], scale[constant] = train[0, constant], 1.0
    z = (filled - center) / scale
    train = np.asfortranarray(z[:n])
    return _Scaled(train, z[n:], train.T @ train, med, center, scale)


def _append(base, extra):
    # The 415-column day-wide design is common to all hours. Reuse its standardized Gram block.
    cross = base.train.T @ extra.train
    gram = np.block([[base.gram, cross], [cross.T, extra.gram]])
    return _Scaled(
        np.asfortranarray(np.column_stack([base.train, extra.train])),
        np.column_stack([base.valid, extra.valid]),
        np.ascontiguousarray(gram),
        np.r_[base.median, extra.median],
        np.r_[base.center, extra.center],
        np.r_[base.scale, extra.scale],
    )


def _dual_gaps(x, y, coefs, alphas):
    # Scale each residual into the feasible Lasso dual set, including at singular Gram matrices.
    residual = y[:, None] - x @ coefs
    max_corr = np.max(np.abs(x.T @ residual), axis=0)
    ratio = np.minimum(1.0, np.divide(len(y) * alphas, max_corr, out=np.ones_like(alphas), where=max_corr > 0))
    squared = np.einsum("ij,ij->j", residual, residual)
    primal = squared / (2 * len(y)) + alphas * np.sum(np.abs(coefs), axis=0)
    dual = (ratio * (y @ residual) - 0.5 * ratio**2 * squared) / len(y)
    return np.abs(primal - dual)


def _certified_path(x, y, xy, alphas):
    # The Lasso solution is linear in alpha between successive LARS knots. This avoids
    # slow coordinate descent along nearly collinear hourly forecast profiles.
    knots, _, solutions = lars_path_gram(
        xy,
        x.gram,
        n_samples=len(y),
        method="lasso",
        alpha_min=float(alphas[-1]),
        max_iter=5000,
    )
    coefs = np.zeros((x.train.shape[1], len(alphas)))
    if len(knots) > 1 and np.all(np.diff(knots) <= 0):
        # For equal knots use the last solution there. Only nonzero-width segments are interpolated.
        keep = np.r_[np.diff(knots) < 0, True]
        knots, solutions = knots[keep], solutions[:, keep]
        if len(knots) > 1:
            lower = np.clip(np.searchsorted(-knots, -alphas, side="right"), 1, len(knots) - 1)
            fraction = np.clip((alphas - knots[lower]) / (knots[lower - 1] - knots[lower]), 0, 1)
            coefs = fraction * solutions[:, lower - 1] + (1 - fraction) * solutions[:, lower]
    gaps = _dual_gaps(x.train, y, coefs, alphas)
    for i in np.flatnonzero(~np.isfinite(gaps) | (gaps > 1e-6)):
        warm = coefs[:, i].copy() if np.isfinite(coefs[:, i]).all() else np.zeros(x.train.shape[1])
        _, corrected, _ = lasso_path(
            x.train,
            y,
            alphas=[alphas[i]],
            precompute=x.gram,
            Xy=xy,
            coef_init=warm,
            check_input=False,
            max_iter=200000,
            tol=1e-6,
        )
        gap = _dual_gaps(x.train, y, corrected, alphas[i : i + 1])[0]
        if not np.isfinite(gap) or gap > 1e-6:
            # scikit-learn scales tol by the squared target norm, so it can stop just above this certificate.
            # Continue from that solution with a tolerance small enough to certify.
            _, corrected, _ = lasso_path(
                x.train,
                y,
                alphas=[alphas[i]],
                precompute=x.gram,
                Xy=xy,
                coef_init=corrected[:, 0].copy(),
                check_input=False,
                max_iter=1_000_000,
                tol=1e-12,
            )
            gap = _dual_gaps(x.train, y, corrected, alphas[i : i + 1])[0]
        coefs[:, i] = corrected[:, 0]
        if not np.isfinite(gap) or gap > 1e-6:
            raise ValueError(
                f"Lasso dual gap {gap} exceeds 1e-6 at absolute alpha {alphas[i]} for matrix {x.train.shape}."
            )
    return coefs


def _path(x, target, ratios):
    center, scale = float(target.mean()), float(target.std())
    coefs = np.zeros((x.train.shape[1], len(ratios)))
    if np.ptp(target) == 0:
        return coefs, float(target[0]), 1.0, 0.0
    y = np.ascontiguousarray((target - center) / scale)
    xy = np.ascontiguousarray(x.train.T @ y)
    alpha_max = float(np.max(np.abs(xy)) / len(y))
    search = np.asarray(ratios) < 1.0  # The zero vector is a minimizer at alpha_max.
    if alpha_max > 0 and search.any():
        coefs[:, search] = _certified_path(x, y, xy, alpha_max * np.asarray(ratios)[search])
    return coefs, center, scale, alpha_max


def _hour_designs(data, basis_name, banks, n, stop):
    basis = data.bases[basis_name]
    shared = _scale(basis.hour(0)[:stop], n) if basis.values.shape[1] == 1 else None
    for hour in range(24):
        base = shared if shared is not None else _scale(basis.hour(hour)[:stop], n)
        for bank in banks:
            x = base if bank == "control" else _append(base, _scale(data.extras[bank][:stop, hour], n))
            yield hour, bank, x


def _pick(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Selection requires finite OOF loss at every assigned option.")
    return int(np.flatnonzero(np.isclose(values, values.min(), rtol=1e-10, atol=1e-12))[0])


def _validation(data, basis, banks, folds):
    sums = {bank: np.zeros((len(folds), len(ALPHA_RATIOS))) for bank in banks}
    hours = np.asarray([(end - n) * 24 for n, end in folds])
    for quarter, (n, end) in enumerate(folds):
        for hour, bank, x in _hour_designs(data, basis, banks, n, end):
            coefs, center, scale, _ = _path(x, data.target[:n, hour], ALPHA_RATIOS)
            err = (x.valid @ coefs) * scale + center - data.target[n:end, hour, None]
            sums[bank][quarter] += np.einsum("ij,ij->j", err, err)
    report = {}
    for bank, sse in sums.items():
        pooled = sse.sum(axis=0) / hours.sum()
        best = _pick(pooled)
        report[bank] = {
            "basis": basis,
            "features": data.names[bank],
            "basis_columns": len(data.bases[basis].names),
            "alpha_ratio": ALPHA_RATIOS[best],
            "validation_mse": float(pooled[best]),
            "oof_mse": pooled.tolist(),
            "oof_mse_by_quarter": (sse / hours[:, None]).tolist(),
        }
    return report


def _refit(data, basis, methods):
    records = {bank: [] for bank in methods}
    activities = {bank: np.zeros((24, len(data.names[bank]))) for bank in methods}
    n = len(data.dates)
    for hour, bank, x in _hour_designs(data, basis, methods, n, n):
        report = methods[bank]
        coefficients, center, scale, alpha_max = _path(x, data.target[:, hour], [report["alpha_ratio"]])
        coef = coefficients[:, 0]
        weight = (scale * coef) / x.scale
        active = np.flatnonzero(weight)
        records[bank].append(
            {
                "hour": hour,
                "intercept": float(center - weight @ x.center),
                "alpha_max": alpha_max,
                "terms": [[int(i), float(weight[i]), float(x.median[i])] for i in active],
            }
        )
        activities[bank][hour] = coef[len(data.bases[basis].names) :]
    for bank, values in activities.items():
        methods[bank]["activity"] = {
            "active_terms_by_hour": [len(m["terms"]) for m in records[bank]],
            "hours_with_active_added_feature": int(np.any(values != 0, axis=1).sum()),
            "active_hours_by_feature": dict(zip(data.names[bank], (values != 0).sum(axis=0).tolist(), strict=True)),
            "added_standardized_coefficients_by_hour": values.tolist(),
        }
    return records


def _design(data):
    folds = _folds(data.dates)
    baselines = {basis: _validation(data, basis, ["control"], folds)["control"] for basis in ("compact", "wide")}
    winner = list(baselines)[_pick([s["validation_mse"] for s in baselines.values()])]
    banks = _validation(data, winner, AUGMENTED, folds)
    chosen = CANDIDATES[_pick([banks[k]["validation_mse"] for k in CANDIDATES])]
    models = {}
    for basis, entry in baselines.items():
        methods = {"control": entry, **(banks if basis == winner else {})}
        fits = _refit(data, basis, methods)
        models[f"{basis}_control"] = fits.pop("control")
        models.update(fits)
    first, stop = folds[0][0], folds[-1][1]
    error = data.previous_week[first:stop] - data.target[first:stop]
    design = {
        "schema": SCHEMA,
        "alpha_ratios": list(ALPHA_RATIOS),
        "winning_basis": winner,
        "winning_bank": chosen,
        "baselines": baselines,
        "banks": {"control": baselines[winner], **banks},
        "weekly_naive": {"validation_mse": float(np.mean(error**2))},
        "folds": [
            {
                "train_start": str(data.dates[0].date()),
                "train_last": str(data.dates[n - 1].date()),
                "validation_start": str(data.dates[n].date()),
                "validation_last": str(data.dates[end - 1].date()),
                "train_days": n,
                "validation_hours": (end - n) * 24,
            }
            for n, end in folds
        ],
        "refit": {"start": str(data.dates[0].date()), "last": str(data.dates[-1].date()), "days": len(data.dates)},
        "basis_features": {basis: v.names for basis, v in data.bases.items()},
        "training_inputs_sha256": data.training_sha256,
        "models": models,
        "model_sha256": _digest(models),
    }
    design["design_sha256"] = _digest(design)
    return design


def _apply(data, locked):
    winner = locked["winning_basis"]
    if locked["training_inputs_sha256"] != data.training_sha256 or locked["basis_features"] != {
        k: v.names for k, v in data.bases.items()
    }:
        raise ValueError("Training inputs or baseline columns differ from the frozen fits.")
    for bank in ("control", *AUGMENTED):
        if locked["banks"][bank]["features"] != data.names[bank]:
            raise ValueError(f"Feature layout changed for {bank}.")
    first = data.dates.get_loc(TEST_START)
    columns = {"actual": data.target[first:].ravel(), "weekly_naive": data.previous_week[first:].ravel()}
    for name in ("compact_control", "wide_control", *AUGMENTED):
        baseline = name in ("compact_control", "wide_control")
        basis = data.bases[name.removesuffix("_control") if baseline else winner]
        prediction = np.empty((len(data.dates) - first, 24))
        for h, model in enumerate(locked["models"][name]):
            if model["hour"] != h:
                raise ValueError("The frozen hourly model order changed.")
            x = basis.hour(h)[first:]
            if not baseline:
                x = np.column_stack([x, data.extras[name][first:, h]])
            prediction[:, h] = model["intercept"]
            if model["terms"]:
                col, weight, med = np.asarray(model["terms"]).T
                values = x[:, col.astype(int)]
                prediction[:, h] += np.where(np.isnan(values), med, values) @ weight
        columns[name] = prediction.ravel()
    columns["control"] = columns[f"{winner}_control"]
    index = pd.date_range(TEST_START, TEST_STOP, freq="h", inclusive="left")
    return pd.DataFrame(columns, index=index)[
        ["actual", "control", "compact_control", "wide_control", "weekly_naive", *AUGMENTED]
    ]


def fit_banks(
    panel: pd.DataFrame, features: dict[str, pd.DataFrame], *, score: bool = False, locked: dict | None = None
):
    """Select and refit before 2014, or apply a digest-checked saved design on the full 2014 clock."""
    if score:
        if (
            not locked
            or locked.get("schema") != SCHEMA
            or locked.get("design_sha256") != _digest({k: v for k, v in locked.items() if k != "design_sha256"})
            or locked.get("model_sha256") != _digest(locked.get("models"))
        ):
            raise ValueError("Scoring requires the saved, unchanged design and its pre-2014 fitted models.")
    elif locked is not None:
        raise ValueError("Design fitting requires unlocked selection.")
    with threadpool_limits(limits=1):
        data = _data(panel, features, TEST_STOP if score else TEST_START)
        if score:
            return locked, _apply(data, locked)
        return _design(data), None
