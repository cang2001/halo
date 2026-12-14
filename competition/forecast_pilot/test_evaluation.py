"""Check target timing, fit partitions and paired feature comparisons for the forecast pilot."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso

from competition.forecast_pilot.evaluation import (
    BASE_FEATURES,
    HORIZON,
    START,
    VARIANCE_FLOOR,
    ForecastEvaluator,
    _Fold,
    _matrices,
)


@pytest.fixture(scope="module")
def panel():
    dates = pd.bdate_range("2009-01-01", "2024-04-30")
    rng = np.random.default_rng(316)
    common = rng.normal(0, 0.01, len(dates))
    data = common[:, None] + rng.normal(0, 0.005, (len(dates), 3))
    return pd.DataFrame(data, index=dates, columns=["A", "B", "C"])


@pytest.fixture(scope="module")
def evaluator(panel):
    return ForecastEvaluator(panel, "A")


def test_current_close_and_five_strictly_future_returns(panel, evaluator):
    t = panel.index.get_loc("2015-04-13")
    rv = panel["A"].iloc[t + 1 : t + HORIZON + 1].pow(2).mean()
    assert evaluator.target.iloc[t] == pytest.approx(np.log(rv + VARIANCE_FLOOR))
    assert evaluator.label_end.iloc[t] == panel.index[t + HORIZON]
    past = panel["A"].iloc[t - 4 : t + 1]
    assert evaluator.base["log_rv_5"].iloc[t] == pytest.approx(np.log(past.pow(2).mean() + VARIANCE_FLOOR))
    market = panel.mean(axis=1).iloc[t - 4 : t + 1]
    assert evaluator.dictionary["market_log_rv_5"].iloc[t] == pytest.approx(
        np.log(market.pow(2).mean() + VARIANCE_FLOOR)
    )
    assert len(set(evaluator.dictionary)) == 34
    assert tuple(evaluator.dictionary.columns[:3]) == BASE_FEATURES


def test_no_label_overlaps_a_scoring_boundary(evaluator):
    for fold in [*evaluator.calibration, evaluator.development]:
        assert evaluator.label_end.iloc[fold.train].max() < evaluator.returns.index[fold.score].min()
    for fold, year in zip(evaluator.calibration, (2018, 2019, 2020), strict=True):
        assert evaluator.label_end.iloc[fold.score].max().year == year
    assert evaluator.label_end.iloc[evaluator.development.score].max() < pd.Timestamp("2024-01-01")


@pytest.mark.parametrize("horizon", [1, np.int64(22)])
def test_configured_horizon_uses_next_sessions_and_purges_every_fold(panel, horizon):
    evaluated = ForecastEvaluator(panel, "A", horizon=horizon)
    returns = evaluated.returns
    index = returns.index
    future_squares = pd.concat([returns.shift(-day).pow(2) for day in range(1, horizon + 1)], axis=1)
    expected = np.log(future_squares.mean(axis=1, skipna=False) + VARIANCE_FLOOR)
    np.testing.assert_allclose(evaluated.target, expected, equal_nan=True)
    assert evaluated.horizon == horizon
    assert evaluated.label_end.iloc[:-horizon].tolist() == index[horizon:].tolist()
    assert evaluated.label_end.iloc[-horizon:].isna().all()
    context = evaluated.context()
    assert f"t+{horizon}" in context["target"]
    for sample in context["validation_diagnostics"]["largest_absolute_errors"]:
        position = index.get_loc(sample["forecast_date"])
        assert sample["label_available_on"] == index[position + horizon].date().isoformat()
    folds = [*evaluated.calibration, evaluated.development]
    periods = [(2018, 2019), (2019, 2020), (2020, 2021), (2021, 2024)]
    origins, ends = index[:-horizon], index[horizon:]
    for fold, (start, stop) in zip(folds, periods, strict=True):
        left, right = pd.Timestamp(start, 1, 1), pd.Timestamp(stop, 1, 1)
        np.testing.assert_array_equal(fold.train, np.flatnonzero((origins >= START) & (ends < left)))
        np.testing.assert_array_equal(fold.score, np.flatnonzero((origins >= left) & (ends < right)))


@pytest.mark.parametrize("horizon", [0, -1, 2.5, "5", True, np.bool_(True)])
def test_forecast_horizon_requires_a_positive_integer(panel, horizon):
    with pytest.raises(ValueError, match="positive integer"):
        ForecastEvaluator(panel, "A", horizon=horizon)


def test_five_sessions_is_still_the_default(panel, evaluator):
    explicit = ForecastEvaluator(panel, "A", horizon=5)
    pd.testing.assert_series_equal(explicit.target, evaluator.target)
    pd.testing.assert_series_equal(explicit.label_end, evaluator.label_end)
    assert explicit.context() == evaluator.context()
    assert explicit.evaluate({}) == evaluator.evaluate({})
    assert explicit.horizon == evaluator.horizon == 5


def test_imputation_and_scaling_only_see_fit_rows():
    data = pd.DataFrame({"x": [1.0, np.nan, 3.0, 999.0, np.nan], "empty": [np.nan] * 4 + [4.0]})
    fold = _Fold(np.arange(3), np.array([3, 4]))
    train, score = _matrices(data, fold)
    assert train[:, 0].mean() == pytest.approx(0.0)
    assert train[:, 0].std() == pytest.approx(1.0)
    assert score[1, 0] == pytest.approx(0.0)
    assert score[0, 0] > 100
    assert np.all(train[:, 1] == 0)


def test_incomplete_proposals_cannot_drop_difficult_dates(panel, evaluator):
    proposed = panel["B"].mask(panel.index.year >= 2022)
    empty = pd.Series(np.nan, index=panel.index)
    baseline = evaluator.evaluate({})
    single = evaluator.evaluate({"partial": proposed})
    padded = evaluator.evaluate({"partial": proposed, "empty": empty})
    for key in ("n_eval", "evaluation_start", "evaluation_end", "baseline_mse"):
        assert single[key] == padded[key] == baseline[key]
    assert single["drop_one_gain"]["partial"] == pytest.approx(single["gain"])
    assert single["validation_drop_one_gain"]["partial"] == pytest.approx(single["validation_gain"])
    assert "empty" not in padded["active"]
    assert padded["drop_one_gain"]["empty"] == pytest.approx(0.0, abs=1e-8)
    json.dumps(padded, allow_nan=False)


def test_development_never_enters_prompt_and_final_holdout_never_enters_scores(panel, evaluator):
    changed = panel.copy()
    changed.loc["2021":"2023", "A"] *= 4
    alternate = ForecastEvaluator(changed, "A")
    assert alternate.context() == evaluator.context()
    assert alternate.reference.mse != pytest.approx(evaluator.reference.mse)
    changed = panel.copy()
    changed.loc["2024":, :] = np.inf
    withheld = ForecastEvaluator(changed, "A")
    assert withheld.evaluate({}) == evaluator.evaluate({})
    json.dumps(withheld.context(), allow_nan=False)


def test_same_named_copy_ablates_only_the_proposal(evaluator):
    score = evaluator.evaluate({"log_rv_5": evaluator.base["log_rv_5"]})
    assert score["n_added"] == 1
    assert score["drop_one_gain"]["log_rv_5"] == pytest.approx(score["gain"])
    assert score["gain"] == pytest.approx(0.0, abs=1e-6)


def test_indexed_losses_pair_fixed_origins_with_a_single_fit(panel, monkeypatch):
    evaluated = ForecastEvaluator(panel, "A", horizon=22)
    additions = {
        "market_log_rv_5": evaluated.dictionary["market_log_rv_5"],
        "log_rv_5": evaluated.base["log_rv_5"],
        "partial": panel.loc[:"2021", "B"],
        "constant": pd.Series(1.0, index=panel.index),
    }
    complete = evaluated.evaluate(additions)
    original_fit = evaluated._fit
    fitted_columns = []

    def counted_fit(features):
        fitted_columns.append(features)
        return original_fit(features)

    monkeypatch.setattr(evaluated, "_fit", counted_fit)
    baseline, baseline_losses = evaluated.evaluate_losses({})
    assert len(fitted_columns) == 0
    metrics, losses = evaluated.evaluate_losses(additions)
    assert len(fitted_columns) == 1
    assert metrics == {k: v for k, v in complete.items() if k not in ("drop_one_gain", "validation_drop_one_gain")}
    assert metrics["features"] == [*BASE_FEATURES, *additions]
    assert "constant" not in metrics["active"]
    origins = evaluated.returns.index[evaluated.development.score]
    pd.testing.assert_index_equal(baseline_losses.index, origins)
    pd.testing.assert_index_equal(losses.index, origins)
    assert baseline_losses.name == losses.name == "squared_error"
    assert baseline["mse"] == baseline_losses.mean()
    assert metrics["mse"] == losses.mean()
    assert metrics["n_eval"] == len(losses)
    assert metrics["evaluation_start"] == origins[0].date().isoformat()
    assert metrics["evaluation_end"] == origins[-1].date().isoformat()

    train, score = _matrices(fitted_columns[0], evaluated.development)
    model = Lasso(alpha=metrics["alpha"], max_iter=10000, tol=1e-5)
    model.fit(train, evaluated.target.iloc[evaluated.development.train])
    residuals = evaluated.target.loc[origins] - model.predict(score)
    np.testing.assert_allclose(losses, residuals.pow(2))

    baseline_losses.iloc[0] = -1.0
    assert evaluated.evaluate_losses({})[1].iloc[0] >= 0.0
    with pytest.raises(ValueError, match="unique timezone-naive dates"):
        evaluated.evaluate_losses({"duplicate": panel["B"].iloc[[0, 0]]})


def test_compact_controls_match_feature_and_proposal_budgets(evaluator):
    report = evaluator.baselines()
    assert report["baseline"]["features"] == list(BASE_FEATURES)
    assert report["dictionary"]["features"] == evaluator.dictionary.columns.tolist()
    for count, control in report["compact_controls"].items():
        candidates = control["candidates"]
        assert len(candidates) == 2
        assert all(c["n_added"] == int(count) for c in candidates)
        assert candidates[control["selected_index"]]["validation_mse"] == min(c["validation_mse"] for c in candidates)
    json.dumps(report, allow_nan=False)
