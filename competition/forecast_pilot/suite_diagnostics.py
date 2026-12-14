"""Cross-fit raw Lasso within training and summarize residual associations for feature proposals."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.domain_evaluation import _Columns, _lasso
from competition.forecast_pilot.pilot import write_json
from competition.forecast_pilot.suite_data import CARDS, load_suite
from competition.forecast_pilot.suite_timeseries import TIME_CARDS


def _folds(groups, chronological):
    blocks = np.array_split(np.arange(len(groups)), 4)
    if chronological:
        return [(np.arange(block[0]), block) for block in blocks[1:]]
    group_number = {g: i % 4 for i, g in enumerate(sorted(set(groups)))}
    assigned = np.array([group_number[g] for g in groups])
    return [(np.flatnonzero(assigned != i), np.flatnonzero(assigned == i)) for i in range(4)]


def _summary(task, data):
    train = data.split == "train"
    x, y, groups = data.features.loc[train], data.target[train].to_numpy(), data.groups[train]
    folds = _folds(groups, task in TIME_CARDS)
    residual = np.full(len(x), np.nan)
    for fit, obs in folds:
        order = np.r_[fit, obs]
        cols = _Columns(x.iloc[order], len(fit), task, include_generic=False)
        pred, _ = _lasso(cols, cols.raw, y[order], len(fit), [0.01])
        residual[obs] = y[obs] - pred[:, 0]
    keep = np.isfinite(residual)
    error = residual[keep]
    centered = error - error.mean()
    scale = np.linalg.norm(centered)
    cols = _Columns(x.iloc[np.flatnonzero(keep)], len(error), task)
    associations = []
    if scale > 0:
        for name in cols.full[len(cols.raw) :]:
            z = cols.z[name]
            r = (z @ centered) / (np.linalg.norm(z) * scale)
            associations.append((name, float(r)))
    top = sorted(associations, key=lambda v: (-abs(v[1]), v[0]))[:3]
    return {
        "out_of_fold_rows": int(keep.sum()),
        "rmse_in_target_sd": round(float(np.sqrt(np.mean(error**2)) / y[keep].std()), 3) if y[keep].std() else None,
        "residual": "observed minus predicted; signed Pearson r on training-only out-of-fold rows",
        "strongest_shape_associations": [{"library_shape": name, "r": round(r, 3)} for name, r in top],
    }


def diagnose(cache, output):
    with threadpool_limits(limits=1):
        tasks = {task: _summary(task, load_suite(task, cache, include_test=False)) for task in CARDS}
    write_json(output, {"schema": "suite_training_residuals_v1", "tasks": tasks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    diagnose(args.cache, args.output)
