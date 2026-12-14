"""Select supervised feature sets on validation data and score their frozen choices on held-out groups."""

import argparse
import gzip
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest, _path, _scale
from competition.forecast_pilot.domain_data import load_domain
from competition.forecast_pilot.domain_formulas import compile_feature, formula_key, standardize_column
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.sources import _write_atomic

TASKS = ("bike", "concrete", "airfoil")
ARMS = ("codex", "qwen", "qwen_demo")
RATIOS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003)
LEAVES = (15, 31)
SEED = 20261207
DRAWS = 5000
SCHEMA = "domain_feature_sets_v1"
BOOST = "hist_gradient_boosting"


def _pretest_digest(frame, target, split, groups):
    ids = (
        [pd.Timestamp(v).isoformat() for v in frame.index]
        if isinstance(frame.index, pd.DatetimeIndex)
        else [str(v) for v in frame.index]
    )
    h = hashlib.sha256(
        _digest(
            {
                "columns": list(frame),
                "row_ids": ids,
                "split": [str(v) for v in split],
                "groups": [str(v) for v in groups],
            }
        ).encode("ascii")
    )
    for values in (frame, target):
        raw = np.array(values, dtype="<f8", order="C", copy=True)
        raw[np.isnan(raw)] = np.nan
        h.update(raw.tobytes())
    return h.hexdigest()


def _partition(data, test):
    labels = ("train", "valid", "test") if test else ("train", "valid")
    split, groups = np.asarray(data.split), np.asarray(data.groups)
    x, y = data.features, data.target
    if (
        not x.index.is_unique
        or not x.columns.is_unique
        or not y.index.equals(x.index)
        or split.shape != (len(x),)
        or groups.shape != split.shape
        or pd.isna(groups).any()
        or set(split) != set(labels)
    ):
        raise ValueError("Domain rows, labels, groups and requested partitions must agree")
    positions = [np.flatnonzero(split == label) for label in labels]
    order = np.concatenate(positions)
    x, y, groups = x.iloc[order], y.iloc[order], groups[order]
    n, dev = len(positions[0]), sum(map(len, positions[:2]))
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Every assigned target must be finite")
    digest = _pretest_digest(x.iloc[:dev], y.iloc[:dev], split[order][:dev], groups[:dev])
    return x, y.to_numpy(dtype=float), groups, n, dev, digest


class _Columns:
    def __init__(self, frame, n, task, *, source_frame=None, include_generic=True):
        self.frame, self.n = frame, n
        self.source_frame = frame if source_frame is None else source_frame
        if not self.source_frame.index.equals(frame.index):
            raise ValueError("Explicit formulas and implicit predictors must use the same rows")
        self.values, self.z = {}, {}
        self.probe = np.linspace(0, n - 1, min(n, 17), dtype=int)
        raw, generic, units, indicators, binary = [], [], {}, {}, []
        for field in frame:
            value = frame[field].to_numpy(dtype=float)
            raw.append(self.add(f"raw/{field}", value))
            finite = value[:n][np.isfinite(value[:n])]
            nonzero = np.abs(finite[finite != 0])
            units[field] = u = value / (np.median(nonzero) if len(nonzero) else 1.0)
            levels = np.unique(finite)
            if task in ("bike", "seoul") and field in ("hour", "dow", "month"):
                for level in levels:
                    name = self.add(f"category/{field}={level:g}", (value == level).astype(float))
                    raw.append(name)
                    indicators[name] = value == level
            elif len(levels) == 2:
                binary.append(field)
            if not include_generic:
                continue
            observed = u[:n][np.isfinite(u[:n])]
            for name, transformed in (
                ("square", u**2),
                ("signed_log1p", np.sign(u) * np.log1p(np.abs(u))),
                ("signed_sqrt", np.sign(u) * np.sqrt(np.abs(u))),
            ):
                generic.append(self.add(f"{name}/{field}", transformed))
            for percentile in (25, 50, 75):
                knot = np.percentile(observed, percentile) if len(observed) else 0.0
                generic.append(self.add(f"hinge{percentile}/{field}", np.maximum(u - knot, 0)))
        if include_generic:
            for a, b in combinations(frame.columns, 2):
                generic.append(self.add(f"product/{a}/{b}", units[a] * units[b]))
                for i, j in ((a, b), (b, a)):
                    generic.append(self.add(f"ratio/{i}/{j}", units[i] / (0.1 + np.abs(units[j]))))
            for name, flag in indicators.items():
                for field in binary:
                    generic.append(self.add(f"product/{name}/{field}", flag * units[field]))
        self.raw, _ = self.screen([], raw)
        self.full, _ = self.screen(self.raw, generic)

    def add(self, name, values):
        self.values[name], z = standardize_column(values, self.n)
        if z is not None:
            self.z[name] = z
        return name

    def screen(self, base, candidates):
        kept, reasons = list(base), []
        probes = np.empty((len(base) + len(candidates), len(self.probe)))
        for i, key in enumerate(base):
            probes[i] = self.z[key][self.probe]
        for name in candidates:
            if name not in self.z:
                reasons.append(
                    "constant" if np.isfinite(self.values[name][: self.n]).any() else "no_finite_train_rows"
                )
                continue
            z = self.z[name]
            p, prior = z[self.probe], probes[: len(kept)]
            dup = None
            for sign in (1, -1):
                matches = np.flatnonzero(np.all(np.abs(prior - sign * p) <= 1e-8, axis=1))
                dup = next((kept[i] for i in matches if np.max(np.abs(z - sign * self.z[kept[i]])) <= 1e-8), None)
                if dup is not None:
                    break
            reasons.append(None if dup is None else f"affine_duplicate:{dup}")
            if dup is None:
                probes[len(kept)] = p
                kept.append(name)
        return kept, reasons

    def proposal(self, base, formulas):
        records, compiled = [], []
        for formula in formulas:
            row = {"formula": formula, "compiled": False, "column": None}
            try:
                key = formula_key(formula)
                name = f"formula/{formula}"
                if name not in self.values:
                    self.add(name, compile_feature(formula, self.source_frame))
                row.update(key=key, compiled=True, column=name)
                compiled.append(name)
            except ValueError as error:
                row["reason"] = str(error)
            records.append(row)
        names, reasons = self.screen(base, compiled)
        for row, reason in zip((r for r in records if r["compiled"]), reasons, strict=True):
            row["reason"] = reason
        return names, {
            "formulas": records,
            "n_offered": len(records),
            "n_compiled": len(compiled),
            "n_retained": len(names) - len(base),
        }

    def matrix(self, names):
        return np.column_stack([self.values[name] for name in names]) if names else np.empty((len(self.frame), 0))

    def forward(self, y, candidates=None, base=None):
        # The greedy baseline returns up to three generic feature names in selection order.
        # y must match the first self.n rows, which contain the training observations.
        # candidates defaults to the generic library and base, whose span is removed first, to the raw inputs.
        candidates = self.full[len(self.raw) :] if candidates is None else list(candidates)
        base = self.raw if base is None else list(base)
        if not candidates or np.ptp(y) == 0:
            return []
        residual = y - y.mean()
        x = np.column_stack([self.z[key] for key in candidates])
        if base:
            # Remove the base predictors' span from both sides so each score measures additional signal.
            raw = np.column_stack([self.z[key] for key in base])
            u, s, _ = np.linalg.svd(raw, full_matrices=False)
            q = u[:, s > 1e-10 * s[0]]
            x -= q @ (q.T @ x)
            residual -= q @ (q.T @ residual)
        selected = []
        for _ in range(3):
            norm = np.linalg.norm(x, axis=0)
            # corr[j] squared is the drop in the training sum of squared errors from adding candidate j.
            corr = np.divide(
                np.abs(x.T @ residual), norm, out=np.zeros_like(norm), where=norm > 1e-8 * np.sqrt(len(y))
            )
            i = int(np.argmax(corr))
            if corr[i] <= 1e-12 * np.linalg.norm(y - y.mean()):
                break
            selected.append(candidates[i])
            q = x[:, i] / norm[i]
            # Remove the chosen direction from both sides before ranking the remaining candidates again.
            x -= np.outer(q, q @ x)
            residual -= q * (q @ residual)
        return selected


def _lasso(columns, names, y, n, ratios):
    if not names:
        return np.full((len(y) - n, len(ratios)), y[:n].mean()), np.zeros((0, len(ratios)))
    x = _scale(columns.matrix(names), n)
    coefficients, center, scale, _ = _path(x, y[:n], ratios)
    prediction = center + scale * (x.valid @ coefficients)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite Lasso prediction on an assigned row")
    return prediction, coefficients


def _boost(columns, names, y, n, leaves):
    if not names:
        return np.full(len(y) - n, y[:n].mean())
    x = _scale(columns.matrix(names), n)
    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.07,
        max_leaf_nodes=leaves,
        min_samples_leaf=15,
        l2_regularization=1,
        early_stopping=False,
        random_state=SEED,
    )
    return model.fit(x.train, y[:n]).predict(x.valid)


def _active(names, coef):
    return [name for name, beta in zip(names, coef, strict=True) if abs(beta) > 1e-8]


def _check_sets(bank):
    if set(bank) != set(ARMS):
        raise ValueError("Expected codex, qwen and qwen_demo proposal arms")
    for sets in bank.values():
        if (
            not isinstance(sets, list)
            or len(sets) != 2
            or any(not isinstance(s, list) or len(s) > 3 or not all(isinstance(v, str) for v in s) for s in sets)
        ):
            raise ValueError("Each arm supplies two lists of at most three scalar expressions")


def _select_task(task, data, bank):
    _check_sets(bank)
    frame, y, groups, n, dev, source = _partition(data, False)
    cols = _Columns(frame, n, task)
    cache = {}

    def search(names):
        key = tuple(names)
        if key not in cache:
            pred, coef = _lasso(cols, names, y, n, RATIOS)
            mse = np.square(pred - y[n:, None]).mean(axis=0)
            i = int(np.argmin(mse))
            cache[key] = {
                "columns": list(names),
                "alpha_ratio": RATIOS[i],
                "validation_mse": float(mse[i]),
                "mse_by_ratio": mse.tolist(),
                "validation_active_columns": _active(names, coef[:, i]),
            }
        return cache[key]

    rank = cols.forward(y[:n])
    # For the greedy baseline, validation chooses how many ranked additions to keep and the Lasso penalty.
    # The zero-length prefix fits the raw predictors alone.
    prefixes = [search(cols.raw + rank[:k]) for k in range(len(rank) + 1)]
    chosen = min(range(len(prefixes)), key=lambda k: prefixes[k]["validation_mse"])
    methods = {
        "raw": search(cols.raw),
        "selection": {**prefixes[chosen], "selected_prefix": chosen},
        "full": search(cols.full),
    }
    attempts = {}
    for arm in ARMS:
        options = []
        for formulas in bank[arm]:
            names, audit = cols.proposal(cols.raw, formulas)
            options.append({**search(names), **audit})
        attempts[arm] = options
        idx = min(range(len(options)), key=lambda i: options[i]["validation_mse"])
        winner = options[idx]
        methods[arm] = {**winner, "selected_set": idx, "raw_fallback": winner["n_retained"] == 0}
        full_names, audit = cols.proposal(cols.full, bank[arm][idx])
        methods[f"full_plus_{arm}"] = {**search(full_names), **audit, "selected_set": idx}
    tree_mse = [float(np.square(y[n:] - _boost(cols, cols.raw, y, n, leaf)).mean()) for leaf in LEAVES]
    best_tree = int(np.argmin(tree_mse))
    methods[BOOST] = {
        "columns": cols.raw,
        "max_leaf_nodes": LEAVES[best_tree],
        "mse_by_leaves": tree_mse,
        "validation_mse": tree_mse[best_tree],
    }
    return {
        "pretest_sha256": source,
        "n_train": n,
        "n_valid": dev - n,
        "n_train_groups": len(np.unique(groups[:n])),
        "n_valid_groups": len(np.unique(groups[n:])),
        "forward_order": rank,
        "prefix_mse": [r["validation_mse"] for r in prefixes],
        "attempts": attempts,
        "methods": methods,
    }


def validate(cache, proposals, output):
    bank = read_json(proposals)
    if set(bank) != set(TASKS):
        raise ValueError("A proposal bank is required for each of the three tasks")
    with threadpool_limits(limits=1):
        tasks = {t: _select_task(t, load_domain(t, cache, include_test=False), bank[t]) for t in TASKS}
    record = {
        "schema": SCHEMA,
        "proposals_sha256": hashlib.sha256(proposals.read_bytes()).hexdigest(),
        "proposals": bank,
        "alpha_ratios": list(RATIOS),
        "tree_leaves": list(LEAVES),
        "tasks": tasks,
    }
    receipt = {"sha256": _digest(record), "payload": record}
    write_json(output / "selection.json", receipt)
    return receipt


def _comparisons(losses, groups, plans, *, draws=DRAWS, seed=SEED):
    """Pair all models on the same uniform cluster draws, retaining each sampled cluster's complete row sum."""
    names = list(losses)
    totals = losses.groupby(np.asarray(groups), sort=False).sum().to_numpy()
    n = len(totals)
    rng = np.random.default_rng(seed)
    boot = np.empty((draws, len(names)))
    for start in range(0, draws, 128):
        count = min(draws - start, 128)
        indices = rng.integers(n, size=(count, n))
        boot[start : start + count] = totals[indices].sum(axis=1)
    observed = totals.sum(axis=0)
    result = {}
    for candidate, comparator in plans:
        i, j = names.index(candidate), names.index(comparator)
        gain = float(1 - observed[i] / observed[j]) if observed[j] > 0 else None
        valid = boot[:, j] > 0
        ci = [None, None]
        if n >= 2 and valid.any():
            ci = np.quantile(1 - boot[valid, i] / boot[valid, j], [0.025, 0.975]).tolist()
        result[f"{candidate}_vs_{comparator}"] = {
            "gain": gain,
            "percent": 100 * gain if gain is not None else None,
            "lower": ci[0],
            "upper": ci[1],
            "lower_percent": None if ci[0] is None else 100 * ci[0],
            "upper_percent": None if ci[1] is None else 100 * ci[1],
            "undefined_draws": int((~valid).sum()),
        }
    return result


def _score_task(task, data, selected, output):
    frame, y, groups, n, dev, source = _partition(data, True)
    if source != selected["pretest_sha256"] or n != selected["n_train"] or dev - n != selected["n_valid"]:
        raise ValueError(f"{task} train/validation rows changed after selection")
    cols = _Columns(frame, n, task)
    predictions, metrics, fits = {}, {}, {}
    for name in ("raw", "selection", "full", *ARMS, *(f"full_plus_{a}" for a in ARMS), BOOST):
        method = selected["methods"][name]
        names = method["columns"]
        for key in names:
            if key.startswith("formula/") and key not in cols.values:
                cols.add(key, compile_feature(key.removeprefix("formula/"), frame))
        if name == BOOST:
            predictions[name] = _boost(cols, names, y, dev, method["max_leaf_nodes"])
            metrics[name] = {"n_columns": len(names), "max_leaf_nodes": method["max_leaf_nodes"]}
        else:
            key = (tuple(names), method["alpha_ratio"])
            if key not in fits:
                pred, coefs = _lasso(cols, names, y, dev, [method["alpha_ratio"]])
                fits[key] = pred[:, 0], _active(names, coefs[:, 0])
            predictions[name], active = fits[key]
            metrics[name] = {
                "n_columns": len(names),
                "active_columns": active,
                "n_active": len(active),
                "n_active_formulas": sum(k.startswith("formula/") for k in active),
                "n_compiled": method.get("n_compiled", 0),
                "n_retained": method.get("n_retained", 0),
                "alpha_ratio": method["alpha_ratio"],
            }
            if "selected_set" in method:
                metrics[name]["selected_set"] = method["selected_set"]
            if "raw_fallback" in method:
                metrics[name]["raw_fallback"] = method["raw_fallback"]
    pred = pd.DataFrame(predictions, index=frame.index[dev:])
    residual = pred.sub(y[dev:], axis=0)
    losses = residual**2
    if not np.isfinite(losses.to_numpy()).all():
        raise ValueError("All models must score the same finite held-out rows")
    for name in metrics:
        metrics[name].update(mse=float(losses[name].mean()), mae=float(residual[name].abs().mean()))
    plans = [(a, b) for b in ("raw", "selection") for a in metrics if a != b]
    plans += [(f"full_plus_{a}", "full") for a in ARMS]
    plans += [("codex", "qwen"), ("codex", "qwen_demo"), ("qwen_demo", "qwen")]
    pred.insert(0, "target", y[dev:])
    pred.insert(0, "group", groups[dev:])
    file = output / f"{task}-predictions.csv.gz"
    archived = gzip.compress(pred.to_csv(index_label="row_id", float_format="%.17g").encode(), mtime=0)
    _write_atomic(file, archived)
    attempts = {
        arm: [{key: row[key] for key in ("n_offered", "n_compiled", "n_retained")} for row in sets]
        for arm, sets in selected["attempts"].items()
    }
    return {
        "n_test": len(pred),
        "n_groups": len(np.unique(groups[dev:])),
        "methods": metrics,
        "attempt_counts": attempts,
        "comparisons": _comparisons(losses, groups[dev:], plans),
        "predictions_file": file.name,
        "predictions_sha256": hashlib.sha256(archived).hexdigest(),
    }


def score_test(cache, selection, output):
    receipt = read_json(selection)
    record = receipt["payload"]
    if receipt["sha256"] != _digest(record) or record["schema"] != SCHEMA or set(record["tasks"]) != set(TASKS):
        raise ValueError("Invalid frozen domain selection receipt")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        tasks = {
            t: _score_task(t, load_domain(t, cache, include_test=True), record["tasks"][t], output) for t in TASKS
        }
    summary = {}
    for name in next(iter(tasks.values()))["comparisons"]:
        rows = [data["comparisons"][name] for data in tasks.values()]
        gains = [r["gain"] for r in rows if r["gain"] is not None]
        positive = sum(g > 0 for g in gains)
        halves = sum(g >= 0.5 for g in gains)
        summary[name] = {
            "assigned_tasks": len(rows),
            "defined_tasks": len(gains),
            "positive": positive,
            "positive_fraction": positive / len(gains) if gains else None,
            "halved_mse": halves,
            "halved_fraction": halves / len(gains) if gains else None,
            "gain_at_least_10pct_and_lower_positive": sum(
                r["gain"] >= 0.10 and r["lower"] > 0 for r in rows if r["gain"] is not None and r["lower"] is not None
            ),
            "equal_task_mean_gain": float(np.mean(gains)) if gains else None,
        }
    report = {
        "schema": SCHEMA,
        "selection_sha256": receipt["sha256"],
        "selection_file_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "tasks": tasks,
        "summary": summary,
    }
    write_json(output / "scorecard.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("validate", "test"):
        sub = commands.add_parser(action)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--proposals" if action == "validate" else "--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.cache, args.proposals, args.output)
    else:
        score_test(args.cache, args.selection, args.output)


if __name__ == "__main__":
    main()
