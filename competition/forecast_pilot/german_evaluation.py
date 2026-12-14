"""Score frozen, one-formula corrections to published German day-ahead LEAR forecasts."""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path

from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.headroom_uncertainty import paired_block_gain
from competition.forecast_pilot.pilot import NEAR_DUPLICATE_CORRELATION
from competition.forecast_pilot.sources import formula

FIRST_DAY = "2016-01-04"
CALIBRATION_END = "2016-10-02"
VALIDATION_START = "2016-10-03"
DESIGN_END = "2016-12-31"
FOLDS = (("2017-01-02", "2017-07-02"), ("2017-07-03", "2017-12-31"))
ALPHAS = tuple(sorted({*np.logspace(0, -4, 81).round(14).tolist(), 0.5, 0.3, 0.03, 0.003, 0.0003}, reverse=True))
CAP = 2
MODES = ("cap2", "exact2", "unrestricted")
RAW_FORMULAS = (
    "(r-market)*lag(market,2)",
    "(r-lag(r,2))*(market-lag(market,2))",
    "abs(r-mean(r,22))",
)
EXTERNAL_FORMULAS = ("r*ext", "ext/(r+market)", "(r-market)*ext")


def _hours(start, end):
    return pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")


def load_german_panel(archive_path: Path, inputs_path: Path, *, end: str = FOLDS[-1][1]) -> pd.DataFrame:
    """Read the published 24-slot delivery days, preserving the benchmark's DST convention and input units."""
    archive = pd.read_csv(archive_path, index_col=0, parse_dates=True).loc[FIRST_DAY:end]
    raw = pd.read_csv(inputs_path, index_col=0, parse_dates=True, skipinitialspace=True).loc[FIRST_DAY:end]
    index = _hours(FIRST_DAY, end)
    if not archive.index.equals(index) or not raw.index.equals(index):
        raise ValueError("Expected aligned, consecutive, timezone-naive benchmark delivery hours")
    if list(raw.columns) != ["Price", "Ampirion Load Forecast", "PV+Wind Forecast"]:
        raise ValueError("Expected the published German Amprion load and PV+wind forecasts in MW")
    if not np.allclose(raw.Price, archive["Real price"], rtol=0, atol=1e-10):
        raise ValueError("The price and predictor archives disagree on the delivery price")
    panel = raw.set_axis(["price", "r", "market"], axis=1).assign(lear=archive["LEAR Ensemble"])
    if not np.isfinite(panel.to_numpy()).all():
        raise ValueError("The price, LEAR forecast and two operator forecasts must be finite")
    return panel


def _standardize(x, begin, y):
    # All location, imputation and scale estimates use this fit's rows. A constant column becomes zero.
    x_fit = x[begin]
    observed = (~np.isnan(x_fit)).any(axis=0)
    medians = np.zeros(x.shape[1])
    medians[observed] = np.nanmedian(x_fit[:, observed], axis=0)
    filled = np.where(np.isnan(x), medians, x)
    x_fit = filled[begin]
    center, scale = x_fit.mean(axis=0), x_fit.std(axis=0)
    constant = np.ptp(x_fit, axis=0) == 0
    center[constant], scale[constant] = x_fit[0, constant], 1.0
    y_fit = y[begin]
    yc, ys = (y_fit[0], 1.0) if np.ptp(y_fit) == 0 else (y_fit.mean(), y_fit.std())
    standardized = (filled - center) / np.where(scale > 0, scale, 1)
    return standardized, (y_fit - yc) / ys, float(yc), float(ys)


@dataclass
class _Fit:
    x: np.ndarray
    coefs: np.ndarray
    center: float
    scale: float

    def predict(self, rows, i):
        return self.center + self.scale * (self.x[rows] @ self.coefs[:, i])

    def counts(self):
        return (self.coefs != 0).sum(axis=0)


def _path(x, y, rows):
    x_std, y_std, center, scale = _standardize(x, rows, y)
    if not np.any(y_std):
        coefs = np.zeros((x.shape[1], len(ALPHAS)))
    else:
        _, coefs, _ = lasso_path(x_std[rows], y_std, alphas=ALPHAS, precompute=True, max_iter=100_000, tol=1e-8)
    return _Fit(x_std, coefs, center, scale)


def _enriched(inputs):
    r, m = inputs["r"], inputs["market"]
    features = {"r": r, "market": m}
    for name in ("r", "market"):
        values = inputs[name]
        for lag in (1, 24, 168):
            features[f"{name}_lag_{lag}"] = values.shift(lag)
        features[f"{name}_ramp_1"] = values.diff()
    # The two forecasts cover different geographic footprints. Their difference and ratio are statistical transforms.
    features["product"] = r * m
    features["squared_difference"] = (r - m).pow(2)
    features["ratio"] = m / r.replace(0, np.nan)
    if "ext" in inputs:
        features["ext"] = inputs["ext"]
        features["asinh_ext"] = np.arcsinh(inputs["ext"])
    return features


def _inputs(panel, external):
    inputs = {"r": panel.r, "market": panel.market}
    if external is not None:
        if not isinstance(external, pd.Series) or not external.index.equals(panel.index):
            raise ValueError("External values must align exactly with the benchmark's hourly delivery slots")
        values = external.astype(float)
        if np.isinf(values).any():
            raise ValueError("Infinite external values cannot represent an as-of observation")
        inputs["ext"] = values
    return inputs


def _validate_panel(panel, end):
    panel = panel.loc[FIRST_DAY:end, ["price", "lear", "r", "market"]]
    if not panel.index.equals(_hours(FIRST_DAY, end)) or not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Expected a finite price, LEAR and both raw forecasts for every published benchmark slot")
    return panel


def _masks(index):
    days = index.normalize()
    calibration = days <= pd.Timestamp(CALIBRATION_END)
    design = days <= pd.Timestamp(DESIGN_END)
    return calibration, design & ~calibration, design


def _alpha_index(path, refit, validation_mse, mode):
    calibration_n, refit_n = path.counts(), refit.counts()
    if mode == "unrestricted":
        return int(np.argmin(validation_mse))
    if mode == "exact2":
        feasible = (calibration_n == CAP) & (refit_n == CAP)
    else:
        feasible = (calibration_n <= CAP) & (refit_n <= CAP)
    picks = np.flatnonzero(feasible)
    # The descending grid gives larger alpha the tie, including in intercept-only fits.
    return int(picks[np.argmin(validation_mse[picks])]) if len(picks) else None


def training_diagnostics(panel: pd.DataFrame, external: pd.Series | None = None) -> dict:
    """Supply prompt context on the 2016 prequential validation residuals of the enriched same-source correction."""
    panel = _validate_panel(panel, DESIGN_END)
    ext = None if external is None else external.loc[FIRST_DAY:DESIGN_END]
    inputs = _inputs(panel, ext)
    basis = _enriched(inputs)
    x = pd.DataFrame(basis).to_numpy()
    y = (panel.price - panel.lear).to_numpy()
    train, valid, design = _masks(panel.index)
    earlier, refit = _path(x, y, train), _path(x, y, design)
    validation_mse = np.array([np.mean((y[valid] - earlier.predict(valid, i)) ** 2) for i in range(len(ALPHAS))])
    i = _alpha_index(earlier, refit, validation_mse, "cap2")
    if i is None:
        raise ValueError("The frozen grid yielded no two-slope calibration model")
    error = pd.Series(y[valid] - earlier.predict(valid, i), index=panel.index[valid])

    def rounded(value):
        return float(np.round(value, 4)) if pd.notna(value) else None

    inputs_summary = {}
    for name, values in inputs.items():
        observed = values[valid]
        corr = observed.corr(error) if observed.nunique() > 1 and error.nunique() > 1 else None
        inputs_summary[name] = {
            "median": rounded(observed.median()),
            "p10": rounded(observed.quantile(0.1)),
            "p90": rounded(observed.quantile(0.9)),
            "coverage": rounded(observed.notna().mean()),
            "correlation_with_validation_error": rounded(corr),
        }
    return {
        "calibration_dates": [FIRST_DAY, CALIBRATION_END],
        "validation_dates": [VALIDATION_START, DESIGN_END],
        "fit_hours": int(train.sum()),
        "validation_hours": int(valid.sum()),
        "target": "Published day-ahead price minus the fixed LEAR Ensemble forecast, EUR/MWh",
        "time_unit": "One benchmark delivery-hour slot; 24 issued load/wind+PV forecasts available together",
        "starting_features": list(basis),
        "slope_cap": CAP,
        "alpha": ALPHAS[i],
        "calibration_nonzero": [name for name, b in zip(basis, earlier.coefs[:, i], strict=True) if b != 0],
        "validation_mse": rounded(validation_mse[i]),
        "validation_mae": rounded(error.abs().mean()),
        "mean_validation_error_by_hour_band": {
            f"{low:02d}-{low + 5:02d}": rounded(error[error.index.hour // 6 == low // 6].mean())
            for low in (0, 6, 12, 18)
        },
        "inputs_in_validation": inputs_summary,
    }


@dataclass
class _Result:
    validation_mse: float | None
    fits: list
    errors: pd.Series

    def summary(self):
        def losses(e):
            return {"hours": len(e), "mse": float(e.pow(2).mean()), "mae": float(e.abs().mean())} if len(e) else None

        return {
            "selection_validation_mse": self.validation_mse,
            "folds": [
                {"dates": [start, end], "fit": fit, "loss": losses(self.errors.loc[start:end])}
                for (start, end), fit in zip(FOLDS, self.fits, strict=True)
            ],
            "pooled": losses(self.errors) if len(self.errors) == 24 * 364 else None,
        }


def _fit_corrections(panel, features):
    x = pd.DataFrame(features).to_numpy()
    if np.isinf(x).any():
        raise ValueError("The correction basis contains an infinite feature value")
    y = (panel.price - panel.lear).to_numpy()
    calibration, validation, design = _masks(panel.index)
    fitted = _path(x, y, calibration)
    validation_errors = y[validation, None] - (fitted.center + fitted.scale * (fitted.x[validation] @ fitted.coefs))
    validation_mse = (validation_errors**2).mean(axis=0)
    errors, fits = {mode: [] for mode in MODES}, {mode: [] for mode in MODES}
    eligible = design.copy()
    for start, end in FOLDS:
        refit = _path(x, y, eligible)
        scoring = panel.index.isin(_hours(start, end))
        for mode in MODES:
            i = _alpha_index(fitted, refit, validation_mse, mode)
            if i is None:
                if mode != "exact2":
                    raise ValueError("No fit on the frozen grid met the common slope cap")
                fits[mode].append(None)
                continue
            coef = {name: float(b) for name, b in zip(features, refit.coefs[:, i], strict=True) if b != 0}
            residual = pd.Series(y[scoring] - refit.predict(scoring, i), index=panel.index[scoring])
            if not np.isfinite(residual).all():
                raise ValueError("Expected a finite forecast for every scored delivery hour")
            errors[mode].append(residual)
            fits[mode].append(
                {
                    "alpha": ALPHAS[i],
                    "calibration_active": int(fitted.counts()[i]),
                    "refit_active": len(coef),
                    "standardized_coefficients": coef,
                    "validation_mse": float(validation_mse[i]),
                    "refit_hours": int(eligible.sum()),
                    "last_refit_day": str(panel.index[eligible][-1].date()),
                }
            )
        eligible = eligible | scoring
    return {
        mode: _Result(
            fits[mode][0]["validation_mse"] if fits[mode][0] else None,
            fits[mode],
            pd.concat(errors[mode]) if errors[mode] else pd.Series(index=pd.DatetimeIndex([]), dtype=float),
        )
        for mode in MODES
    }


def _unadjusted(panel):
    error = panel.price - panel.lear
    selected = error.loc[VALIDATION_START:DESIGN_END].pow(2).mean()
    correction = {
        "kind": "fixed_published_lear",
        "calibration_active": 0,
        "refit_active": 0,
        "standardized_coefficients": {},
    }
    return _Result(float(selected), [correction.copy() for _ in FOLDS], error.loc[FOLDS[0][0] : FOLDS[-1][1]])


def _near_columns(observed, reference):
    equivalents = []
    for name, values in reference.items():
        aligned = pd.concat([observed, values.loc[:DESIGN_END]], axis=1).dropna()
        if (
            len(aligned) >= 100
            and aligned.nunique().min() > 1
            and abs(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])) >= NEAR_DUPLICATE_CORRELATION
        ):
            equivalents.append(name)
    return equivalents


def _feature(expr, inputs, dictionary):
    # Admission, equivalence and source-use diagnostics are determined on design inputs alone.
    historical = {name: values.loc[:DESIGN_END] for name, values in inputs.items()}
    observed = formula(expr, historical)
    clean = observed.dropna()
    if len(clean) < 100 or len(clean) < 0.9 * len(observed) or clean.nunique() < 2:
        raise ValueError("Requires 90% finite design-hour coverage, 100 observations and a varying value")
    x = pd.DataFrame(dictionary).loc[clean.index].to_numpy()
    columns, target, _, _ = _standardize(x, np.ones(len(x), dtype=bool), clean.to_numpy())
    fit = np.linalg.lstsq(columns, target, rcond=None)[0]
    relative_rmse = float(np.sqrt(np.mean((target - columns @ fit) ** 2)))
    uses_ext = any(isinstance(n, ast.Name) and n.id == "ext" for n in ast.walk(ast.parse(expr.strip(), mode="eval")))
    source_effect = False
    if uses_ext:
        ext = historical["ext"]
        rng = np.random.default_rng(20261207)
        permuted = pd.Series(rng.permutation(ext.to_numpy()), index=ext.index)
        changed = formula(expr, {**historical, "ext": permuted})
        source_effect = not np.allclose(observed, changed, rtol=1e-9, atol=1e-10, equal_nan=True)
    return {
        "formula": expr,
        "design_coverage": float(len(clean) / len(observed)),
        "near_existing": _near_columns(observed, dictionary),
        "design_linear_span_relative_rmse": relative_rmse,
        "outside_design_linear_span": relative_rmse > 1e-8,
        "uses_external_input": uses_ext,
        "changes_when_design_external_permuted": source_effect,
    }


def _interval(candidate, comparator, power, draws):
    def daily(error):
        return error.abs().pow(power).groupby(error.index.normalize()).mean().to_frame("price")

    left, right = daily(candidate), daily(comparator)
    if right.to_numpy().max() == 0:
        return {"gain": None, "block_length": 28, "lower": None, "upper": None, "undefined_draws": draws}
    if (right.to_numpy() > 0).all() and left.equals(right):
        return {"gain": 0.0, "block_length": 28, "lower": 0.0, "upper": 0.0, "undefined_draws": 0}
    interval = paired_block_gain(left, right, [28], draws=draws, seed=20261207)
    return {"gain": interval["gain"], **interval["intervals"][0]}


def _comparison(candidate, comparator, draws):
    def period(start, end):
        left, right = candidate.errors.loc[start:end], comparator.errors.loc[start:end]
        if len(left) != len(_hours(start, end)) or not left.index.equals(right.index):
            return None
        return {"hours": len(left), "mse": _interval(left, right, 2, draws), "mae": _interval(left, right, 1, draws)}

    return {
        "folds": [period(start, end) for start, end in FOLDS],
        "pooled": period(FOLDS[0][0], FOLDS[-1][1]),
    }


def _select(methods, names, mode):
    eligible = [n for n in dict.fromkeys(names) if mode in methods[n] and methods[n][mode].validation_mse is not None]
    if not eligible:
        return None
    best = min(methods[n][mode].validation_mse for n in eligible)
    # Algebraically identical augmented fits can differ in their final floating-point digits.
    return next(n for n in eligible if np.isclose(methods[n][mode].validation_mse, best, rtol=1e-10, atol=1e-12))


def evaluate_german(
    panel: pd.DataFrame,
    proposals: dict[str, str | None],
    external: dict[str, pd.Series | None] | None = None,
    *,
    draws: int = 10_000,
    daily_path: Path | None = None,
) -> dict:
    """Score three ordered, frozen raw JSON expressions with one matched classical ticket for each offered source."""
    if len(proposals) != 3 or not all(isinstance(k, str) and k for k in proposals):
        raise ValueError("Supply the three ordered, named proposal tickets from one arm")
    if external is None:
        external = dict.fromkeys(proposals)
    if external.keys() != proposals.keys():
        raise ValueError("Supply one corresponding source series or None for every assigned ticket")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws <= 0:
        raise ValueError("Expected a positive integer number of bootstrap draws")
    panel = _validate_panel(panel, FOLDS[-1][1])
    raw = _inputs(panel, None)
    raw_dictionary = _enriched(raw)
    lear = _unadjusted(panel)
    methods = {"lear": {"cap2": lear, "unrestricted": lear}}

    def add(name, features):
        methods[name] = _fit_corrections(panel, features)
        return name

    common = [
        "lear",
        add("raw", raw),
        add("raw_product", {**raw, "product": raw_dictionary["product"]}),
        add("enriched_raw", raw_dictionary),
    ]
    source_groups = []
    tickets = {}
    previous_qwen = {}
    for pos, (ticket, raw_reply) in enumerate(proposals.items()):
        ext = external[ticket]
        inputs = _inputs(panel, ext)
        basis = _enriched(inputs)
        simple = {**raw}
        if ext is None:
            control, restricted_control, controls = "enriched_raw", "raw", list(common)
        else:
            duplicate = next((s for values, s in source_groups if values.equals(inputs["ext"])), None)
            key = duplicate if duplicate is not None else f"source_{len(source_groups) + 1}"
            control = f"{key}/enriched"
            controls = [*common, f"{key}/level", f"{key}/asinh", f"{key}/level_and_asinh", control]
            restricted_control = controls[-2]
            simple.update(ext=basis["ext"], asinh_ext=basis["asinh_ext"])
            if duplicate is None:
                source_groups.append((inputs["ext"], key))
                add(controls[-4], {**raw, "ext": basis["ext"]})
                add(controls[-3], {**raw, "asinh_ext": basis["asinh_ext"]})
                add(restricted_control, simple)
                add(control, basis)
        row = {
            "has_external": ext is not None,
            "rich_control": control,
            "restricted_control": restricted_control,
            "eligible_controls": controls,
        }
        classical = (RAW_FORMULAS if ext is None else EXTERNAL_FORMULAS)[pos]
        classical_design = {}
        for label, expr in (("classical", classical), ("qwen", raw_reply)):
            method = f"{label}/{ticket}"
            try:
                if expr is None:
                    raise ValueError("Missing completed model call")
                if label == "qwen":
                    expr = parse_expression(expr, ext is not None)
                audit = _feature(expr, inputs, basis)
            except (ValueError, TypeError, RecursionError, OverflowError) as exc:
                missing = raw_reply is None and label == "qwen"
                row[label] = {
                    "status": "missing" if missing else "invalid",
                    "error": str(exc),
                    "formula": expr,
                    "methods": {},
                }
                continue
            # Numerical failures on later rows are visible errors. They never retroactively change 2016 admission.
            values = formula(expr, inputs)
            if label == "classical":
                classical_design[ticket] = values.loc[:DESIGN_END]
            else:
                design_values = values.loc[:DESIGN_END]
                audit["near_preceding_qwen_tickets"] = _near_columns(design_values, previous_qwen)
                audit["near_matched_classical"] = bool(_near_columns(design_values, classical_design))
                previous_qwen[ticket] = design_values
            options = {
                "restricted": add(f"{method}/restricted", {**simple, "addition": values}),
                "rich": add(f"{method}/rich", {**basis, "addition": values}),
            }
            row[label] = {"status": "valid", "methods": options, **audit}
        tickets[ticket] = row

    comparisons = {}
    comparison_keys = {}

    def compare(left, right, mode):
        right_mode = "cap2" if right == "lear" else mode
        if left is None or right is None or mode not in methods[left] or right_mode not in methods[right]:
            return None
        pair = (left, right, mode)
        if pair not in comparison_keys:
            key = f"{mode}:{left}::{right}"
            comparisons[key] = _comparison(methods[left][mode], methods[right][right_mode], draws)
            comparison_keys[pair] = key
        return comparison_keys[pair]

    counts = {s: sum(row["qwen"]["status"] == s for row in tickets.values()) for s in ("valid", "invalid", "missing")}
    banks = {}
    for mode in MODES:
        all_controls = [name for row in tickets.values() for name in row["eligible_controls"]]
        reference = _select(methods, all_controls, mode)
        choices = {"corrected_control": reference}
        for label in ("classical", "qwen"):
            entries = [name for row in tickets.values() for name in row[label]["methods"].values()]
            choices[label] = _select(methods, [*all_controls, *entries], mode)
        for row in tickets.values():
            matched = _select(methods, row["eligible_controls"], mode)
            selected = {}
            joint_removals = {}
            for label in ("qwen", "classical"):
                options = row[label]["methods"]
                assigned = _select(methods, [*row["eligible_controls"], *options.values()], mode)
                selected[label] = None if row[label]["status"] == "missing" else assigned
                basis_name = next((basis for basis, name in options.items() if name == assigned), None)
                joint_removals[label] = compare(assigned, row[f"{basis_name}_control"], mode) if basis_name else None
            qwen, classical = selected["qwen"], selected["classical"]
            row[mode] = {
                "best_control": matched,
                "assigned_qwen_method": qwen,
                "assigned_classical_method": classical,
                "qwen_selected_joint_removal": joint_removals["qwen"],
                "classical_selected_joint_removal": joint_removals["classical"],
                "qwen_vs_rich_joint_removal": compare(row["qwen"]["methods"].get("rich"), row["rich_control"], mode),
                "classical_vs_rich_joint_removal": compare(
                    row["classical"]["methods"].get("rich"), row["rich_control"], mode
                ),
                "qwen_vs_best_control": compare(qwen, matched, mode),
                "qwen_vs_matched_classical": compare(qwen, classical, mode),
                "qwen_vs_unadjusted_lear": compare(qwen, "lear", mode),
            }
        selected_ticket = next(
            (ticket for ticket, row in tickets.items() if choices["qwen"] in row["qwen"]["methods"].values()), None
        )
        same_source = tickets[selected_ticket][mode]["best_control"] if selected_ticket is not None else reference
        winner = tickets.get(selected_ticket)
        primary = compare(choices["qwen"], same_source, mode)
        comparison = comparisons[primary] if primary is not None else {}
        pooled = comparison.get("pooled")
        folds = comparison.get("folds", [None, None])
        gate = {
            "all_three_calls_returned": counts["missing"] == 0,
            "both_folds_mse_gain_at_least_3pct": (
                None
                if any(f is None or f["mse"]["gain"] is None for f in folds)
                else all(f["mse"]["gain"] >= 0.03 for f in folds)
            ),
            "positive_pooled_95pct_lower_bound": (
                None if not pooled or pooled["mse"]["lower"] is None else pooled["mse"]["lower"] > 0
            ),
        }
        banks[mode] = {
            "selected": choices,
            "selected_qwen_ticket": selected_ticket,
            "selected_same_source_control": same_source,
            "selected_addition_active_by_fold": [
                fit is not None and "addition" in fit["standardized_coefficients"]
                for fit in methods[choices["qwen"]][mode].fits
            ]
            if winner
            else [False, False],
            "selected_addition_outside_rich_span_and_not_near_existing": (
                winner["qwen"]["outside_design_linear_span"] and not winner["qwen"]["near_existing"]
            )
            if winner
            else None,
            "qwen_vs_same_source_control": primary,
            "qwen_selected_joint_removal": winner[mode]["qwen_selected_joint_removal"] if winner else None,
            "qwen_full_rich_joint_removal": winner[mode]["qwen_vs_rich_joint_removal"] if winner else None,
            "qwen_vs_corrected_control_bank": compare(choices["qwen"], reference, mode),
            "qwen_vs_classical": compare(choices["qwen"], choices["classical"], mode),
            "qwen_vs_unadjusted_lear": compare(choices["qwen"], "lear", mode),
            "classical_vs_corrected_control": compare(choices["classical"], reference, mode),
            "gate": {**gate, "all_conditions_hold": all(v is True for v in gate.values())},
        }
    if daily_path is not None:
        records = []
        for name, candidates in methods.items():
            for mode, result in candidates.items():
                error = result.errors
                losses = (
                    pd.DataFrame({"mse": error.pow(2), "mae": error.abs()}).groupby(error.index.normalize()).mean()
                )
                records.append(losses.rename_axis("day").reset_index().assign(method=name, mode=mode))
        pd.concat(records, ignore_index=True).to_csv(daily_path, index=False, float_format="%.17g")
    return {
        "protocol": {
            "calibration": [FIRST_DAY, CALIBRATION_END],
            "validation": [VALIDATION_START, DESIGN_END],
            "folds": FOLDS,
            "alphas": ALPHAS,
            "slope_cap": CAP,
            "hours_per_day": 24,
            "classical_raw": RAW_FORMULAS,
            "classical_external": EXTERNAL_FORMULAS,
            "draws": draws,
            "seed": 20261207,
            "block_days": 28,
            "primary": "2016-selected augmented strategy versus its 2016-selected eligible same-source control",
            "selection": "Minimum 2016 validation MSE, unaugmented controls first, then fixed ticket and basis order",
            "selection_tie_tolerance": {"relative": 1e-10, "absolute": 1e-12},
            "feature_time": "24 ordered delivery slots per published benchmark day, all raw exogenous forecasts known at the prior auction",
            "external_transform": "arcsinh(ext / one native unit), followed by fold-fitted standardization",
        },
        "counts": {"assigned": 3, **counts},
        "tickets": tickets,
        "methods": {k: {mode: m.summary() for mode, m in values.items()} for k, values in methods.items()},
        "banks": banks,
        "comparisons": comparisons,
    }
