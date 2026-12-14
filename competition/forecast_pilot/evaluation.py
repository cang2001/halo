"""Evaluate industry log-variance forecasts using expanding, label-purged Lasso fits."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HORIZON = 5
VARIANCE_FLOOR = 1e-12
BASE_FEATURES = ("log_rv_1", "log_rv_5", "log_rv_22")
ALPHAS = (0.1, 0.03, 0.01, 0.003, 0.001)
START = pd.Timestamp("2010-01-01")
HOLDOUT = pd.Timestamp("2024-01-01")

# Each prefix is a fixed proposal. The two proposals per size can be selected on validation.
COMPACT_ORDERS = (
    ("market_log_rv_5", "downside_log_rv_22", "max_abs_5", "residual_log_rv_22"),
    ("market_log_rv_22", "mean_return_5", "negative_fraction_22", "market_mean_abs_5"),
)


def _panel(returns: pd.DataFrame, industry: str) -> pd.DataFrame:
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.index.tz is not None:
        raise ValueError("Supply a timezone-naive trading-date DatetimeIndex")
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("Trading dates must be sorted and unique")
    if not returns.columns.is_unique or industry not in returns:
        raise ValueError(f"Expected distinct industry columns including {industry!r}")
    panel = returns.loc[returns.index < HOLDOUT].astype(float)
    if np.isinf(panel.to_numpy()).any():
        raise ValueError("Industry returns must be finite or missing")
    return panel


def _log_rv(squares: pd.Series, window: int) -> pd.Series:
    return np.log(squares.rolling(window).mean() + VARIANCE_FLOOR)


def _dictionary(panel: pd.DataFrame, industry: str) -> pd.DataFrame:
    """Return 34 fixed columns from past and current decimal returns, including the three baseline columns."""
    r = panel[industry]
    squared = r**2
    absolute = r.abs()
    market = panel.mean(axis=1)
    market_squared = market**2
    residual_squared = (r - market) ** 2
    negative = r.lt(0).astype(float).where(r.notna())
    features = {f"log_rv_{w}": _log_rv(squared, w) for w in (1, 5, 22, 2, 10, 66, 126)}
    features.update({f"mean_return_{w}": r.rolling(w).mean() for w in (1, 5, 22, 66)})
    for side, part in (("upside", r.clip(lower=0)), ("downside", r.clip(upper=0))):
        features.update({f"{side}_log_rv_{w}": _log_rv(part**2, w) for w in (5, 22, 66)})
    for w in (5, 22):
        features[f"negative_fraction_{w}"] = negative.rolling(w).mean()
        features[f"max_abs_{w}"] = absolute.rolling(w).max()
        features[f"mean_abs_{w}"] = absolute.rolling(w).mean()
    for w in (10, 22):
        features[f"autocorr_{w}"] = r.rolling(w).corr(r.shift(1))
    features.update({f"market_log_rv_{w}": _log_rv(market_squared, w) for w in (1, 5, 22)})
    features.update({f"residual_log_rv_{w}": _log_rv(residual_squared, w) for w in (5, 22)})
    features.update({f"market_corr_{w}": r.rolling(w).corr(market) for w in (22, 66)})
    features.update({f"market_mean_abs_{w}": market.abs().rolling(w).mean() for w in (5, 22)})
    return pd.DataFrame(features, index=panel.index).replace([np.inf, -np.inf], np.nan)


def dictionary_features(returns: pd.DataFrame, industry: str) -> pd.DataFrame:
    """Build the fixed dictionary through 2023. Every rolling window includes the forecast origin's close."""
    return _dictionary(_panel(returns, industry), industry)


@dataclass(frozen=True)
class _Fold:
    train: np.ndarray
    score: np.ndarray


def _fold(index: pd.DatetimeIndex, label_end: pd.Series, eligible: pd.Series, start: str, stop: str) -> _Fold:
    left, right = pd.Timestamp(start), pd.Timestamp(stop)
    train = np.flatnonzero(eligible & (index >= START) & (label_end < left))
    score = np.flatnonzero(eligible & (index >= left) & (label_end < right))
    if not train.size or not score.size:
        raise ValueError(f"Need training and fully observed scoring labels for {start} through {stop} (exclusive)")
    return _Fold(train, score)


def _matrices(features: pd.DataFrame, fold: _Fold) -> tuple[np.ndarray, np.ndarray]:
    train = features.iloc[fold.train]
    # A feature never observed while fitting is constant zero in that fit.
    medians = train.median().fillna(0.0)
    train = train.fillna(medians).to_numpy()
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(features.iloc[fold.score].fillna(medians).to_numpy())


@dataclass(frozen=True)
class _Fit:
    development_squared_errors: np.ndarray
    alpha: float
    active: list[str]
    validation_errors: np.ndarray
    validation_alphas: dict[str, float]

    @property
    def mse(self) -> float:
        return float(np.mean(self.development_squared_errors))

    @property
    def validation_mse(self) -> float:
        return float(np.mean(self.validation_errors**2))


class ForecastEvaluator:
    """Reuse the target, partitions, dictionary and reference fit across proposals for one industry."""

    def __init__(self, returns: pd.DataFrame, industry: str, *, horizon: int = HORIZON):
        if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("Forecast horizon must be a positive integer number of trading sessions")
        self.horizon = int(horizon)
        panel = _panel(returns, industry)
        self.industry = industry
        self.returns = panel[industry]
        self.dictionary = _dictionary(panel, industry)
        self.base = self.dictionary.loc[:, list(BASE_FEATURES)]
        self.target = _log_rv(self.returns**2, self.horizon).shift(-self.horizon)
        index = self.returns.index
        self.label_end = index.to_series().shift(-self.horizon)
        eligible = self.target.notna() & self.base.notna().all(axis=1)
        self.calibration = [
            _fold(index, self.label_end, eligible, f"{year}-01-01", f"{year + 1}-01-01") for year in (2018, 2019, 2020)
        ]
        self.development = _fold(index, self.label_end, eligible, "2021-01-01", "2024-01-01")
        self.validation_rows = np.concatenate([fold.score for fold in self.calibration[1:]])
        self.reference = self._fit(self.base)
        if min(self.reference.mse, self.reference.validation_mse) <= 0:
            raise ValueError("Relative MSE requires positive baseline error in validation and development")

    def _fit(self, features: pd.DataFrame) -> _Fit:
        target = self.target.to_numpy()
        past_sse = np.zeros(len(ALPHAS))
        validation_sse = np.zeros(len(ALPHAS))
        validation_errors = []
        validation_alphas = {}
        with threadpool_limits(limits=1, user_api="blas"):
            for year, fold in zip((2018, 2019, 2020), self.calibration, strict=True):
                train, score = _matrices(features, fold)
                model = Lasso(warm_start=True, max_iter=10000, tol=1e-5)
                errors = []
                for alpha in ALPHAS:
                    model.set_params(alpha=alpha).fit(train, target[fold.train])
                    errors.append(target[fold.score] - model.predict(score))
                errors = np.stack(errors)
                sse = (errors**2).sum(axis=1)
                if year > 2018:
                    # The alpha used to construct a historical residual saw only earlier calendar blocks.
                    chosen = int(np.argmin(past_sse))
                    validation_errors.append(errors[chosen])
                    validation_alphas[str(year)] = ALPHAS[chosen]
                    validation_sse += sse
                past_sse += sse
            alpha = ALPHAS[int(np.argmin(validation_sse))]
            train, score = _matrices(features, self.development)
            model = Lasso(alpha=alpha, max_iter=10000, tol=1e-5).fit(train, target[self.development.train])
            errors = target[self.development.score] - model.predict(score)
        active = features.columns[model.coef_ != 0].tolist()
        return _Fit(errors**2, alpha, active, np.concatenate(validation_errors), validation_alphas)

    def _result(self, fitted: _Fit, names: list[str], columns: list[str] | None = None) -> dict:
        dates = self.returns.index[self.development.score]
        columns = names if columns is None else columns
        return {
            "mse": fitted.mse,
            "baseline_mse": self.reference.mse,
            "gain": 1 - fitted.mse / self.reference.mse,
            "validation_mse": fitted.validation_mse,
            "validation_gain": 1 - fitted.validation_mse / self.reference.validation_mse,
            "validation_alpha_by_year": fitted.validation_alphas,
            "n_eval": len(dates),
            "evaluation_start": dates[0].date().isoformat(),
            "evaluation_end": dates[-1].date().isoformat(),
            "n_added": len(names),
            "features": [*BASE_FEATURES, *names],
            "active": [name for name, column in zip(names, columns, strict=True) if column in fitted.active],
            "alpha": fitted.alpha,
        }

    def _fit_additions(self, additions: dict[str, pd.Series]) -> tuple[_Fit, pd.DataFrame, dict[str, str]]:
        for name, series in additions.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Addition names must be nonempty strings")
            if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
                raise ValueError(f"Addition {name!r} needs a trading-date-indexed Series")
            if not series.index.is_unique or series.index.tz is not None:
                raise ValueError(f"Addition {name!r} needs unique timezone-naive dates")
        # A model may name its proposal after a baseline column. An ablation must only remove the proposal.
        columns = {name: f"proposal/{name}" for name in additions}
        extra = pd.DataFrame(additions, index=self.base.index, dtype=float).replace([np.inf, -np.inf], np.nan)
        extra = extra.rename(columns=columns)
        features = self.base.join(extra)
        fitted = self._fit(features) if additions else self.reference
        return fitted, features, columns

    def evaluate_losses(self, additions: dict[str, pd.Series]) -> tuple[dict, pd.Series]:
        """Return ordinary fit metrics and squared errors by development forecast date from the same fit."""
        fitted, _, columns = self._fit_additions(additions)
        result = self._result(fitted, list(columns), list(columns.values()))
        dates = self.returns.index[self.development.score]
        losses = pd.Series(fitted.development_squared_errors, index=dates, name="squared_error", copy=True)
        return result, losses

    def evaluate(self, additions: dict[str, pd.Series]) -> dict:
        """Score on fixed dates and refit each ablation, retaining every baseline column."""
        fitted, features, columns = self._fit_additions(additions)
        result = self._result(fitted, list(columns), list(columns.values()))
        result["drop_one_gain"] = {}
        result["validation_drop_one_gain"] = {}
        for name, column in columns.items():
            reduced = self._fit(features.drop(columns=column)) if len(columns) > 1 else self.reference
            result["drop_one_gain"][name] = (reduced.mse - fitted.mse) / self.reference.mse
            result["validation_drop_one_gain"][name] = (
                reduced.validation_mse - fitted.validation_mse
            ) / self.reference.validation_mse
        return result

    def context(self) -> dict:
        """Summarize honest baseline forecast errors whose targets matured by the end of 2020."""
        rows = self.validation_rows
        index = self.returns.index
        errors = pd.Series(self.reference.validation_errors, index=index[rows])
        rv = self.base["log_rv_22"].iloc[rows]
        negative = self.returns.iloc[rows] < 0

        def mean_or_none(values: pd.Series) -> float | None:
            return float(values.mean()) if not values.empty else None

        largest = errors.abs().nlargest(3).index
        last_train = self.calibration[1].train
        window = "t+1" if self.horizon == 1 else f"t+1 through t+{self.horizon}"
        return {
            "industry": self.industry,
            "target": f"log(mean of squared decimal industry returns at {window}, plus 1e-12)",
            "prediction_timing": "At the close of trading day t, after observing industry and market returns for t.",
            "baseline_features": {
                f"log_rv_{w}": f"log(mean of squared industry returns over {w} trading days ending at t, plus 1e-12)"
                for w in (1, 5, 22)
            },
            "train_dates": [index[last_train[0]].date().isoformat(), index[last_train[-1]].date().isoformat()],
            "validation_dates": [index[rows[0]].date().isoformat(), index[rows[-1]].date().isoformat()],
            "validation_diagnostics": {
                "n": len(rows),
                "mse": self.reference.validation_mse,
                "alpha_by_year": self.reference.validation_alphas,
                "mean_error_actual_minus_prediction": float(errors.mean()),
                "mean_error_after_negative_return": mean_or_none(errors[negative]),
                "mean_error_after_nonnegative_return": mean_or_none(errors[~negative]),
                "mean_error_low_trailing_variance_quartile": mean_or_none(errors[rv <= rv.quantile(0.25)]),
                "mean_error_high_trailing_variance_quartile": mean_or_none(errors[rv >= rv.quantile(0.75)]),
                "largest_absolute_errors": [
                    {
                        "forecast_date": date.date().isoformat(),
                        "label_available_on": self.label_end[date].date().isoformat(),
                        "observed": float(self.target[date]),
                        "prediction": float(self.target[date] - errors[date]),
                    }
                    for date in largest
                ],
            },
        }

    def baselines(self) -> dict:
        """Score the three baseline columns, the full dictionary and two fixed proposals at each compact budget."""
        names = [name for name in self.dictionary if name not in BASE_FEATURES]
        compact = {}
        for size in range(1, len(COMPACT_ORDERS[0]) + 1):
            candidates = []
            for order in COMPACT_ORDERS:
                chosen = list(order[:size])
                fitted = self._fit(self.dictionary.loc[:, [*BASE_FEATURES, *chosen]])
                candidates.append(self._result(fitted, chosen))
            compact[str(size)] = {
                "candidates": candidates,
                "selected_index": min(range(len(candidates)), key=lambda i: candidates[i]["validation_mse"]),
            }
        return {
            "baseline": self._result(self.reference, []),
            "dictionary": self._result(self._fit(self.dictionary), names),
            "compact_controls": compact,
            "context": self.context(),
        }


def baselines(returns: pd.DataFrame, industry: str) -> dict:
    return ForecastEvaluator(returns, industry).baselines()


def evaluate(returns: pd.DataFrame, industry: str, additions: dict[str, pd.Series]) -> dict:
    return ForecastEvaluator(returns, industry).evaluate(additions)
