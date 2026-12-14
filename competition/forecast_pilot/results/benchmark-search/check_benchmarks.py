"""Replay the electricity, realized variance and bicycle demand comparisons."""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from competition.forecast_pilot.headroom_uncertainty import paired_block_gain


def finance_reference(path):
    """Recreate the two nested forecasts in corrected Table 12, with and without its range rule."""
    with ZipFile(path) as archive:
        data = archive.read("BPQ_replication_code_data/BPQ2016_Data.zip")
    with ZipFile(BytesIO(data)) as files:
        workbook = files.read("BPQ2016_Data/Market/SP500_RV_5min.xlsx")
    with ZipFile(BytesIO(workbook)) as book:
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    observations = []
    for row in sheet.findall(".//{*}sheetData/{*}row"):
        number = int(row.attrib["r"])
        if 2 <= number <= 4097:
            cells = {cell.attrib["r"]: cell.findtext("{*}v") for cell in row.findall("{*}c")}
            observations.append([float(cells[f"{column}{number}"]) for column in ("B", "C")])
    rv, rq = np.asarray(observations).T
    if len(rv) != 4096 or (rq < 0).any():
        raise ValueError("Unexpected S&P 500 workbook contents")
    series = pd.Series(rv)
    root_rq = np.sqrt(rq)
    x = np.column_stack(
        (np.ones(len(rv)), rv, series.rolling(5).mean(), series.rolling(22).mean(), root_rq, rv * root_rq)
    )
    results = {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "score_dates": len(rv) - 1000}
    for window in ("rolling", "expanding"):
        raw_errors, filtered_errors, replacements = [], [], []
        for t in range(1000, len(rv)):
            previous = rv[t - 1000 : t]
            start = t - 1000 + 21 if window == "rolling" else 21
            predictions = []
            for width in (5, 6):
                slopes = np.linalg.lstsq(x[start : t - 1, :width], rv[start + 1 : t], rcond=None)[0]
                predictions.append(x[t - 1, :width] @ slopes)
            predictions = np.asarray(predictions)
            outside = (predictions < previous.min()) | (predictions > previous.max())
            raw_errors.append((predictions - rv[t]) ** 2)
            filtered_errors.append((np.where(outside, previous.mean(), predictions) - rv[t]) ** 2)
            replacements.append(outside)
        raw, filtered = np.mean(raw_errors, axis=0), np.mean(filtered_errors, axis=0)
        results[window] = {
            "without_range_rule_mse": raw.tolist(),
            "without_range_rule_gain": 1 - raw[1] / raw[0],
            "with_range_rule_mse": filtered.tolist(),
            "with_range_rule_gain": 1 - filtered[1] / filtered[0],
            "replacements_baseline_candidate": np.sum(replacements, axis=0).tolist(),
        }
    return results


def electricity(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    expected = pd.date_range(df.index[0], periods=728 * 24, freq="h")
    if not df.index.equals(expected):
        raise ValueError(f"Expected 104 complete weeks of hourly predictions in {path}")
    actual = df["Real price"]
    absolute = df[["LEAR Ensemble", "DNN Ensemble"]].sub(actual, axis=0).abs()
    if not np.isfinite(absolute.to_numpy()).all():
        raise ValueError(f"Missing price or prediction in {path}")
    mae, mse = absolute.mean(), absolute.pow(2).mean()
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dates": [str(df.index[0].date()), str(df.index[-1].date())],
        "hours": len(df),
        "lear_mae": mae.iloc[0],
        "dnn_mae": mae.iloc[1],
        "mae_gain": 1 - mae.iloc[1] / mae.iloc[0],
        "lear_mse": mse.iloc[0],
        "dnn_mse": mse.iloc[1],
        "mse_gain": 1 - mse.iloc[1] / mse.iloc[0],
    }


def spy_panel(spy_path, vix_path):
    spy = pd.read_csv(spy_path, usecols=["DT", "RV5", "RQ5"], index_col="DT", parse_dates=True)
    vix = pd.read_csv(vix_path, usecols=["DATE", "CLOSE"], index_col="DATE", parse_dates=True)["CLOSE"]
    for series in (spy, vix):
        if not series.index.is_monotonic_increasing or not series.index.is_unique:
            raise ValueError("Expected sorted, unique dates in each source")
    if not spy.index.isin(vix.index).all():
        raise ValueError("The VIX calendar is missing a SPY observation date")
    if (spy[["RV5", "RQ5"]] < 0).any().any():
        raise ValueError("Expected nonnegative realized variance and quarticity")
    # A later update to the VIX file should not change the historical sample.
    calendar = vix.loc[spy.index.min() : spy.index.max()].index
    rv = spy["RV5"]
    root_rq = np.sqrt(spy["RQ5"])
    inputs = (
        pd.DataFrame(
            {
                "daily": rv,
                "weekly": rv.rolling(5).mean(),
                "monthly": rv.rolling(22).mean(),
                "root_rq": root_rq,
                "prior_vix_squared": vix.shift().pow(2).reindex(spy.index),
                "interaction": rv * root_rq,
                "target": rv.reindex(calendar).shift(-1),
                "target_date": calendar.to_series().shift(-1),
            }
        )
        .dropna()
        .set_index("target_date")
    )
    if not np.isfinite(inputs.to_numpy()).all():
        raise ValueError("Nonfinite SPY inputs or labels")
    return inputs


def fitted_lasso(x, y, alpha):
    x_scaler = StandardScaler().fit(x)
    y_scaler = StandardScaler().fit(y.to_numpy().reshape(-1, 1))
    model = Lasso(alpha=alpha, max_iter=100_000, tol=1e-9)
    model.fit(x_scaler.transform(x), y_scaler.transform(y.to_numpy().reshape(-1, 1)).ravel())
    return x_scaler, y_scaler, model


def predictions(fit, x):
    x_scaler, y_scaler, model = fit
    standardized = model.predict(x_scaler.transform(x))
    return y_scaler.inverse_transform(standardized.reshape(-1, 1)).ravel()


def fit_and_score(train, valid, refit, score, columns, cap):
    best = None
    for alpha in (1, 0.5, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001):
        train_fit = fitted_lasso(train[columns], train.target, alpha)
        final_fit = fitted_lasso(refit[columns], refit.target, alpha)
        if any(np.count_nonzero(fit[2].coef_) > cap for fit in (train_fit, final_fit)):
            continue
        validation_mse = np.mean((valid.target - predictions(train_fit, valid[columns])) ** 2)
        if best is None or validation_mse < best[0]:
            best = validation_mse, alpha, final_fit
    if best is None:
        raise ValueError(f"No feasible Lasso with {cap} slopes")
    validation_mse, alpha, final_fit = best
    errors = score.target - predictions(final_fit, score[columns])
    active = [name for name, coef in zip(columns, final_fit[2].coef_, strict=True) if coef != 0]
    return errors, {
        "alpha": alpha,
        "active": active,
        "validation_mse": validation_mse,
        "mse": errors.pow(2).mean(),
        "mae": errors.abs().mean(),
    }


def spy_comparison(panel, cap):
    columns = ["daily", "weekly", "monthly", "root_rq", "prior_vix_squared"]
    folds = (panel.loc[:"2016"], panel.loc["2017"], panel.loc[:"2017"], panel.loc["2018":"2019"])
    before, baseline = fit_and_score(*folds, columns, cap)
    after, candidate = fit_and_score(*folds, [*columns, "interaction"], cap)
    before, after = before.pow(2).to_frame("SPY"), after.pow(2).to_frame("SPY")
    years = before.index.year
    return {
        "baseline": baseline,
        "candidate": candidate,
        "n_by_year": {str(year): int((years == year).sum()) for year in sorted(set(years))},
        "gain_by_year": (1 - after.SPY.groupby(years).mean() / before.SPY.groupby(years).mean()).to_dict(),
        "pooled": paired_block_gain(after, before, [22]),
    }


def price_comparison(archive_path, inputs_path):
    archive = pd.read_csv(archive_path, index_col=0, parse_dates=True)
    inputs = pd.read_csv(inputs_path, index_col=0, parse_dates=True, skipinitialspace=True)
    if not inputs.index.is_unique or len(inputs.columns) != 3:
        raise ValueError("Expected one price and two operator forecasts per timestamp")
    inputs = inputs.loc[archive.index].copy()
    inputs.columns = ["price", "load", "renewables"]
    if not np.allclose(inputs.price, archive["Real price"], rtol=0, atol=1e-10):
        raise ValueError("Prices in the predictor and forecast archives differ")
    inputs["interaction"] = inputs.load * inputs.renewables
    inputs["target"] = inputs.price - archive["LEAR Ensemble"]
    if not np.isfinite(inputs.to_numpy()).all():
        raise ValueError("Expected complete operator forecasts")
    train_hours, refit_hours = 39 * 7 * 24, 52 * 7 * 24
    score = inputs.iloc[refit_hours:]
    folds = (inputs.iloc[:train_hours], inputs.iloc[train_hours:refit_hours], inputs.iloc[:refit_hours], score)
    columns = ["load", "renewables"]
    before, baseline = fit_and_score(*folds, columns, 2)
    after, candidate = fit_and_score(*folds, [*columns, "interaction"], 2)
    raw = score.target
    dnn = score.price - archive.loc[score.index, "DNN Ensemble"]

    def day_losses(errors):
        return errors.pow(2).groupby(errors.index.normalize()).mean().to_frame("price")

    return {
        "input_sha256": hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
        "dates": [str(score.index[0].date()), str(score.index[-1].date())],
        "calibration_hours": train_hours,
        "validation_hours": refit_hours - train_hours,
        "score_hours": len(score),
        "baseline": baseline,
        "candidate": candidate,
        "lear_mse": raw.pow(2).mean(),
        "lear_mae": raw.abs().mean(),
        "dnn_vs_lear_mse_gain": 1 - dnn.pow(2).mean() / raw.pow(2).mean(),
        "candidate_vs_baseline": paired_block_gain(day_losses(after), day_losses(before), [28]),
        "candidate_vs_lear": paired_block_gain(day_losses(after), day_losses(raw), [28]),
    }


def bike_comparison(path):
    with ZipFile(path) as source:
        with source.open("hour.csv") as file:
            hour = pd.read_csv(file, usecols=["dteday", "hr", "cnt", "temp", "hum"], parse_dates=["dteday"])
        with source.open("day.csv") as file:
            calendar = pd.read_csv(file, usecols=["dteday", "workingday"], parse_dates=["dteday"]).set_index("dteday")
    days = pd.date_range(calendar.index.min(), calendar.index.max(), freq="D")
    if not calendar.index.equals(days):
        raise ValueError("Expected a complete calendar of workdays and holidays")
    kind = calendar.workingday

    def wide(column):
        return hour.pivot(index="dteday", columns="hr", values=column).reindex(index=days, columns=range(24))

    counts = wide("cnt")
    seasonal = sum(counts.shift(7 * w) for w in range(1, 5)) / 4
    profiles = [counts.where(kind.eq(level), axis=0).shift(1).rolling(28, min_periods=3).mean() for level in (0, 1)]
    change = (kind - kind.shift(1)).abs()
    index = pd.date_range(days[0], periods=len(days) * 24, freq="h")
    panel = pd.DataFrame(
        {
            "yesterday": counts.shift(1).to_numpy().ravel(),
            "last_week": counts.shift(7).to_numpy().ravel(),
            "day_type_profile": np.where(kind.to_numpy()[:, None] == 1, profiles[1], profiles[0]).ravel(),
            "workingday": np.repeat(kind.to_numpy(), 24),
            "day_type_change": np.repeat(change.to_numpy(), 24),
            "prior_temp": wide("temp").shift(1).to_numpy().ravel(),
            "prior_humidity": wide("hum").shift(1).to_numpy().ravel(),
            "target": (counts - seasonal).to_numpy().ravel(),
        },
        index=index,
    ).dropna()
    panel["interaction"] = panel.day_type_change * (panel.yesterday - panel.last_week)
    columns = [c for c in panel if c not in ("target", "interaction")]
    score = panel.loc["2012-07":"2012-12"]
    folds = (panel.loc["2011"], panel.loc["2012-01":"2012-06"], panel.loc[:"2012-06"], score)
    before, baseline = fit_and_score(*folds, columns, 4)
    after, candidate = fit_and_score(*folds, [*columns, "interaction"], 4)
    test_days = pd.date_range("2012-07-01", "2012-12-31", freq="D")

    def daily_sum(errors):
        return errors.pow(2).groupby(errors.index.normalize()).sum().reindex(test_days, fill_value=0).to_frame("bikes")

    return {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train_hours": len(folds[0]),
        "validation_hours": len(folds[1]),
        "score_hours": len(score),
        "score_days_with_observations": score.index.normalize().nunique(),
        "baseline": baseline,
        "candidate": candidate,
        "seasonal_mse": score.target.pow(2).mean(),
        "seasonal_mae": score.target.abs().mean(),
        "candidate_vs_baseline": paired_block_gain(daily_sum(after), daily_sum(before), [14]),
        "candidate_vs_seasonal": paired_block_gain(daily_sum(after), daily_sum(score.target), [14]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    panel = spy_panel(args.data / "spy.csv", args.data / "vix.csv")
    # Hash the effective source rows, as Cboe appends new prices to its download every day.
    effective_sha = hashlib.sha256(panel.to_csv(float_format="%.17g").encode()).hexdigest()
    evidence = {
        "finance_reference": finance_reference(args.data / "corrected.zip"),
        "bike": bike_comparison(args.data / "bikes.zip"),
        "electricity": {m: electricity(args.data / f"{m}.csv") for m in ("DE", "NP", "PJM", "BE", "FR")},
        "price_interaction": {
            m: price_comparison(args.data / f"{m}.csv", args.data / f"inputs_{m}.csv") for m in ("DE", "NP")
        },
        "spy": {
            "source_sha256": hashlib.sha256((args.data / "spy.csv").read_bytes()).hexdigest(),
            "effective_panel_sha256": effective_sha,
            "n_by_target_year": panel.groupby(panel.index.year).size().to_dict(),
            "four_slopes": spy_comparison(panel, 4),
            "unrestricted": spy_comparison(panel, 6),
        },
    }
    sys.stdout.write(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
