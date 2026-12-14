"""Fit strong classical regressors and an equal-budget expression search for the feature-design screens.

Every model sees only the train-screened raw predictors. Rows before ``n`` fit the model and later rows are
predicted, so the same call serves validation (``n`` = training rows) and the frozen refit (``n`` = train+valid).
"""

import warnings
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge, lasso_path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

from competition.forecast_pilot.belgian_lasso import _scale
from competition.forecast_pilot.domain_formulas import compile_feature, standardize_column

# Each grid entry is one validation candidate. Grids are fixed before any study runs.
GRIDS: dict[str, list[dict]] = {
    "forest": [{"min_samples_leaf": m, "max_features": f} for m in (1, 5) for f in (1.0, 0.5)],
    "boost": [{"max_leaf_nodes": leaves, "learning_rate": rate} for leaves in (7, 15, 31, 63) for rate in (0.03, 0.1)],
    "mlp": [{"alpha": alpha} for alpha in (1e-4, 1e-2, 1.0)],
    "kernel": [{"gamma": gamma, "alpha": alpha} for gamma in (0.03, 0.1, 0.3) for alpha in (1e-3, 1e-1)],
    "spline": [{"knots": knots} for knots in (4, 8)],
    "poly": [{"degree": degree} for degree in (2, 3, 4, 6)],
}
# A polynomial basis larger than this is skipped: its Lasso path would dominate the run time.
POLY_MAX_COLUMNS = 3500
KERNEL_COMPONENTS = 800
# The expression search forms pairwise products among this many top-ranked single-input transforms.
SEARCH_TOP_UNARY = 40
FOREST_TREES = 300
BOOST_ITERATIONS = 500
MLP_EARLY_STOPPING_MIN_ROWS = 50


def _continuous(x_train: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Mark columns with more than two distinct training values."""
    return np.array([len(np.unique(column)) > 2 for column in x_train.T], dtype=bool)


def lasso_path_fit(
    matrix: NDArray[np.float64], y: NDArray[np.float64], n: int, ratios
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit a Lasso path on rows before ``n`` and return predictions for the rest and the coefficients.

    Both arrays have one column per penalty ratio; coefficients are on standardized columns. The suite's
    certified path refuses wide, collinear spline and polynomial bases, so this uses scikit-learn's
    coordinate-descent path on the same penalty ratios; dropping those candidates would weaken the ceiling.
    """
    x = _scale(matrix, n)
    target = y[:n]
    center, scale = float(target.mean()), float(target.std())
    if scale == 0:
        return np.full((len(y) - n, len(ratios)), center), np.zeros((matrix.shape[1], len(ratios)))
    standardized = (target - center) / scale
    alpha_max = float(np.max(np.abs(x.train.T @ standardized)) / n)
    _, coefficients, _ = lasso_path(
        x.train, standardized, alphas=alpha_max * np.asarray(ratios, dtype=float), max_iter=50_000, tol=1e-7
    )
    prediction = center + scale * (x.valid @ coefficients)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite Lasso prediction on an assigned row")
    return prediction, coefficients


def _lasso_predictions(matrix: NDArray[np.float64], y: NDArray[np.float64], n: int, ratios) -> NDArray[np.float64]:
    """Return predictions for rows after ``n`` at every penalty ratio."""
    return lasso_path_fit(matrix, y, n, ratios)[0]


def basis_columns(kind: str, params: dict, z: NDArray[np.float64], n: int) -> int:
    """Return the number of expanded columns a spline or polynomial candidate would build."""
    continuous = int(_continuous(z[:n]).sum())
    binary = z.shape[1] - continuous
    if kind == "poly":
        total = 1
        for i in range(1, params["degree"] + 1):
            total = total * (continuous + i) // i
        return total - 1 + binary
    if kind == "spline":
        return continuous * (params["knots"] + 1) + binary + z.shape[1] * (z.shape[1] - 1) // 2
    raise ValueError(f"Unexpected basis kind {kind!r}")


def _expansion(kind: str, params: dict, z: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    """Expand standardized predictors into a spline or polynomial basis fitted on the first ``n`` rows."""
    continuous = _continuous(z[:n])
    smooth, binary = z[:, continuous], z[:, ~continuous]
    if kind == "poly":
        expanded = PolynomialFeatures(params["degree"], include_bias=False).fit(smooth[:n]).transform(smooth)
        return np.column_stack([expanded, binary])
    # Additive cubic splines with linear extrapolation, plus every pairwise product of the standardized inputs.
    splines = SplineTransformer(n_knots=params["knots"], degree=3, extrapolation="linear", include_bias=False)
    pairs = [z[:, i] * z[:, j] for i, j in combinations(range(z.shape[1]), 2)]
    return np.column_stack([splines.fit(smooth[:n]).transform(smooth), binary, *pairs])


def classical_predictions(
    kind: str, params: dict, matrix: NDArray[np.float64], y: NDArray[np.float64], n: int, ratios, seed: int
) -> tuple[NDArray[np.float64], bool]:
    """Fit one strong classical candidate on rows before ``n`` and predict the rest.

    Returns the predictions, shaped ``(rows - n, len(ratios))`` for spline and polynomial Lasso and
    ``(rows - n,)`` otherwise, and whether the fit finished without a convergence warning.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        prediction = _fit_predict(kind, params, matrix, y, n, ratios, seed)
    return prediction, not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def _fit_predict(kind, params, matrix, y, n, ratios, seed):
    """Dispatch one candidate kind; see ``classical_predictions``."""
    x = _scale(matrix, n)
    z = np.vstack([x.train, x.valid])
    target = y[:n]
    if kind in ("poly", "spline"):
        return _lasso_predictions(_expansion(kind, params, z, n), y, n, ratios)
    if kind == "forest":
        model = RandomForestRegressor(n_estimators=FOREST_TREES, random_state=seed, n_jobs=1, **params)
        return model.fit(x.train, target).predict(x.valid)
    if kind == "boost":
        model = HistGradientBoostingRegressor(
            max_iter=BOOST_ITERATIONS,
            min_samples_leaf=15,
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
            **params,
        )
        return model.fit(x.train, target).predict(x.valid)
    if kind not in ("mlp", "kernel"):
        raise ValueError(f"Unexpected classical kind {kind!r}")
    # Both fit a standardized target; the scale is restored below.
    center, spread = float(target.mean()), float(target.std()) or 1.0
    target = (target - center) / spread
    if kind == "mlp":
        model = MLPRegressor(
            hidden_layer_sizes=(64, 64),
            alpha=params["alpha"],
            max_iter=2000,
            # Early stopping holds out 10% of training rows and needs several of them.
            early_stopping=n >= MLP_EARLY_STOPPING_MIN_ROWS,
            n_iter_no_change=25,
            random_state=seed,
        )
        prediction = model.fit(x.train, target).predict(x.valid)
    else:
        # The RBF width is scaled by the input count so one grid serves every task.
        features = Nystroem(
            gamma=params["gamma"] / z.shape[1], n_components=min(KERNEL_COMPONENTS, n), random_state=seed
        ).fit(x.train)
        model = Ridge(alpha=params["alpha"]).fit(features.transform(x.train), target)
        prediction = model.predict(features.transform(x.valid))
    return center + spread * prediction


def _unary_formulas(field: str, values: NDArray[np.float64]) -> list[str]:
    """List the single-input transforms the search may use, restricted to the field's training domain."""
    finite = values[np.isfinite(values)]
    if len(np.unique(finite)) <= 2:
        return [field]
    powers = [f"sq({field})", f"{field}*sq({field})", f"sq(sq({field}))", f"{field}*sq(sq({field}))"]
    powers.append(f"sq({field})*sq(sq({field}))")
    low = float(finite.min())
    if low > 0:
        domain = [f"sqrt({field})", f"log({field})", f"1/{field}"]
    elif low >= 0:
        domain = [f"sqrt({field})"]
    else:
        domain = [f"abs({field})", f"pos({field})"]
    return [field, *powers, *domain]


def expression_pool(frame, n: int, y_train: NDArray[np.float64], base_z: list[NDArray[np.float64]]) -> list[str]:
    """Build the candidate formulas: single-input powers and domain transforms, then products of the strongest.

    Products are formed among the ``SEARCH_TOP_UNARY`` transforms whose training values best explain the
    residual of ``y_train`` after the ``base_z`` span is removed, which keeps the pool linear in input count.
    """
    unary = [f for field in frame for f in _unary_formulas(field, frame[field].to_numpy(dtype=float)[:n])]
    scores = {}
    q = None
    if base_z:
        u, s, _ = np.linalg.svd(np.column_stack(base_z), full_matrices=False)
        q = u[:, s > 1e-10 * s[0]]
    residual = y_train - y_train.mean()
    if q is not None:
        residual = residual - q @ (q.T @ residual)
    for formula in unary:
        _, z = standardize_column(compile_feature(formula, frame), n)
        if z is None:
            continue
        if q is not None:
            z = z - q @ (q.T @ z)
        norm = float(np.linalg.norm(z))
        scores[formula] = abs(float(z @ residual)) / norm if norm > 1e-8 * np.sqrt(n) else 0.0
    ranked = sorted(scores, key=lambda f: (-scores[f], unary.index(f)))[:SEARCH_TOP_UNARY]
    field_of = {f: field for field in frame for f in _unary_formulas(field, frame[field].to_numpy(dtype=float)[:n])}
    products = [f"({a})*({b})" for a, b in combinations(ranked, 2) if field_of[a] != field_of[b]]
    return [f for f in unary if f not in frame.columns] + products
