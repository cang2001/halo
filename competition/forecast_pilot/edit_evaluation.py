"""Freeze source-block deletions, feature replacements and matched keep/mask controls before test scoring."""

import argparse
import gzip
import hashlib
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.domain_data import load_domain
from competition.forecast_pilot.domain_evaluation import (
    DRAWS,
    RATIOS,
    SEED,
    _active,
    _Columns,
    _comparisons,
    _lasso,
    _partition,
)
from competition.forecast_pilot.domain_evaluation import TASKS as ORIGINAL_TASKS
from competition.forecast_pilot.domain_formulas import formula_inputs
from competition.forecast_pilot.feature_edits import prepare_plan
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.sources import _write_atomic

TASKS = (*ORIGINAL_TASKS, "seoul")
BASES = ("raw", "full")
SEEDS = (17, 83)
SCHEMA = "source_block_edits_v1"
METHODS = ("baseline", "add", "edit", "keep", "mask", "proposed_edit", "proposed_keep", "proposed_mask")
PAIRS = (
    ("edit", "keep"),
    ("edit", "add"),
    ("edit", "baseline"),
    ("mask", "baseline"),
    ("keep", "baseline"),
    ("edit", "mask"),
    ("add", "baseline"),
    ("proposed_edit", "proposed_keep"),
    ("proposed_edit", "proposed_mask"),
    ("proposed_edit", "baseline"),
    ("proposed_keep", "baseline"),
    ("proposed_mask", "baseline"),
)


def _first_min(values, *, scale=None):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scoring requires a finite loss for every candidate")
    best = values.min()
    tolerance = 1e-12 * (max(1.0, abs(best)) if scale is None else scale)
    return int(np.flatnonzero(values <= best + tolerance)[0])


def _basis(frame, n, task, basis, removed):
    # Rebuilding also allows an eligible surviving source to replace an affine duplicate that was removed.
    survivors = frame.drop(columns=list(removed))
    return _Columns(survivors, n, task, source_frame=frame, include_generic=basis == "full")


def _input_fields(names, available):
    fields = set()
    for name in names:
        kind, body = name.split("/", 1)
        if kind == "formula":
            fields.update(formula_inputs(body))
        else:
            # An indicator interaction is named product/category/field=level/binary_field.
            pieces = body.split("/")
            if len(pieces) == 3 and pieces[0] == "category":
                pieces = pieces[1:]
            fields.update(part.partition("=")[0] for part in pieces)
    if fields.difference(available):
        raise ValueError("A fitted column refers to an unrecognized source field")
    return [s for s in available if s in fields]


def _design(columns, basis, removed, formulas):
    implicit = columns.full if basis == "full" else columns.raw
    names, audit = columns.proposal(implicit, formulas)
    if audit["n_compiled"] != len(formulas):
        raise ValueError("A previously admitted explicit expression failed to compile on its original sources")
    retained = [r["formula"] for r in audit["formulas"] if r["reason"] is None]
    explicit_reads = set().union(*(formula_inputs(f) for f in retained))
    kept = list(columns.frame)
    inventory = {
        "removed": list(removed),
        "retained_sources": kept,
        "formulas": list(formulas),
        "retained_formulas": retained,
        "formula_checks": audit["formulas"],
        "columns": names,
        "n_columns": len(names),
        "n_implicit": len(implicit),
        "removed_still_read": [s for s in removed if s in explicit_reads],
        "removed_no_longer_required": [s for s in removed if s not in explicit_reads],
        "construction_inputs": _input_fields(names, columns.source_frame.columns),
    }
    return names, inventory


def _backward(frame, y, task):
    """Order source removals by lowest remaining training OLS RSS, with an intercept and grouped calendar levels."""
    residual = y - y.mean()
    energy = float(residual @ residual)
    removed, rounds = [], []
    for _ in range(min(3, len(frame.columns))):
        rss = {}
        for name in frame:
            if name in removed:
                continue
            cols = _basis(frame, len(frame), task, "raw", [*removed, name])
            error = residual
            if cols.raw:
                x = np.column_stack([cols.z[k] for k in cols.raw])
                error = residual - x @ np.linalg.lstsq(x, residual, rcond=1e-10)[0]
            rss[name] = float(error @ error)
        winner = list(rss)[_first_min(list(rss.values()), scale=energy)]
        removed.append(winner)
        rounds.append(rss)
    return removed, rounds


def _select_task(task, data, bank):
    if (
        not isinstance(bank, dict)
        or set(bank) != {"add", "edit"}
        or any(not isinstance(plans, list) or len(plans) != len(SEEDS) for plans in bank.values())
    ):
        raise ValueError("Each task must provide two assigned proposals in each add/edit arm")
    frame, y, groups, n, dev, source = _partition(data, False)
    prepared = {}
    for arm in ("add", "edit"):
        for seed, actions in zip(SEEDS, bank[arm], strict=True):
            prepared[f"{arm}_{seed}"] = {
                "seed": seed,
                "arm": arm,
                "submitted": actions,
                **prepare_plan(actions, frame.iloc[:n], arm=arm),
            }

    @lru_cache(maxsize=1)
    def columns(basis, removed):
        return _basis(frame, n, task, basis, removed)

    fits = {}

    @cache
    def tune(basis, removed, formulas):
        cols = columns(basis, removed)
        names, details = _design(cols, basis, removed, formulas)
        key = tuple(names)
        if key not in fits:
            pred, coef = _lasso(cols, names, y, n, RATIOS)
            mse = np.square(pred - y[n:, None]).mean(axis=0)
            i = _first_min(mse)
            fits[key] = {
                "alpha_ratio": RATIOS[i],
                "validation_mse": float(mse[i]),
                "mse_by_ratio": mse.tolist(),
                "validation_active_columns": _active(names, coef[:, i]),
            }
        return {**details, **fits[key]}

    deletion_order, rss = _backward(frame.iloc[:n], y[:n], task)
    bases = {}
    for basis in BASES:
        identity = {"selected_plan": "identity", **tune(basis, (), ())}
        options = {
            key: {"selected_plan": key, **tune(basis, tuple(p["removed"]), tuple(p["formulas"]))}
            for key, p in prepared.items()
        }
        methods = {"baseline": identity}
        for arm in ("add", "edit"):
            choices = [options[f"{arm}_{seed}"] for seed in SEEDS]
            candidates = [identity, *choices]
            methods[arm] = candidates[_first_min([c["validation_mse"] for c in candidates])]
            if arm == "edit":
                methods["proposed_edit"] = choices[_first_min([c["validation_mse"] for c in choices])]
        for edit, keep, mask in (("edit", "keep", "mask"), ("proposed_edit", "proposed_keep", "proposed_mask")):
            selected = methods[edit]
            plan = selected["selected_plan"]
            methods[keep] = {"selected_plan": plan, **tune(basis, (), tuple(selected["formulas"]))}
            methods[mask] = {"selected_plan": plan, **tune(basis, tuple(selected["removed"]), ())}
        bases[basis] = {"attempts": options, "methods": methods}
        if basis == "raw":
            prefixes = [tune(basis, tuple(deletion_order[:k]), ()) for k in range(len(deletion_order) + 1)]
            scores = [p["validation_mse"] for p in prefixes]
            k = _first_min(scores)
            methods["backward"] = {"selected_plan": f"backward_{k}", **prefixes[k]}
            bases[basis]["backward"] = {
                "order": deletion_order,
                "training_rss_after_deletion": rss,
                "prefix_validation_mse": scores,
                "selected_prefix": k,
            }
    return {
        "pretest_sha256": source,
        "n_train": n,
        "n_valid": dev - n,
        "n_train_groups": len(np.unique(groups[:n])),
        "n_valid_groups": len(np.unique(groups[n:])),
        "source_fields": list(frame),
        "attempts": prepared,
        "bases": bases,
    }


def validate(cache, proposals, output):
    bank = read_json(proposals)
    if set(bank) != set(TASKS):
        raise ValueError("The edit panel requires all four tasks")
    with threadpool_limits(limits=1):
        tasks = {t: _select_task(t, load_domain(t, cache, include_test=False), bank[t]) for t in TASKS}
    record = {
        "schema": SCHEMA,
        "seeds": list(SEEDS),
        "alpha_ratios": list(RATIOS),
        "tasks": tasks,
        "proposals_sha256": hashlib.sha256(proposals.read_bytes()).hexdigest(),
    }
    receipt = {"sha256": _digest(record), "payload": record}
    write_json(output / "selection.json", receipt)
    return receipt


def _archive(task, output, index, y, groups, predictions):
    panel = pd.DataFrame(predictions)
    names = list(panel)
    panel.insert(0, "target", y)
    panel.insert(0, "group", [str(g) for g in groups])
    ids = [v.isoformat() for v in index] if isinstance(index, pd.DatetimeIndex) else list(map(str, index))
    panel.insert(0, "row_id", ids)
    file = output / f"{task}-predictions.csv.gz"
    packed = gzip.compress(panel.to_csv(index=False, float_format="%.17g").encode(), mtime=0)
    _write_atomic(file, packed)
    replay = pd.read_csv(
        file, dtype={"group": str, "row_id": str}, float_precision="round_trip", keep_default_na=False
    )
    if (
        list(replay) != list(panel)
        or replay.row_id.tolist() != ids
        or replay.group.tolist() != panel.group.tolist()
        or not np.array_equal(replay[["target", *names]].to_numpy(), panel[["target", *names]].to_numpy())
    ):
        raise ValueError(f"{task} archived targets, row IDs, clusters or predictions failed round-trip verification")
    return replay, file.name, hashlib.sha256(file.read_bytes()).hexdigest()


def _score_task(task, data, selected, output):
    frame, y, groups, n, dev, source = _partition(data, True)
    if source != selected["pretest_sha256"] or n != selected["n_train"] or dev - n != selected["n_valid"]:
        raise ValueError(f"{task} pretest row fingerprint changed after selection")

    @lru_cache(maxsize=1)
    def columns(basis, removed):
        return _basis(frame, n, task, basis, removed)

    fits, predictions, bases = {}, {}, {}
    for basis in BASES:
        metrics = {}
        for method in (*METHODS, *(("backward",) if basis == "raw" else ())):
            frozen = selected["bases"][basis]["methods"][method]
            cols = columns(basis, tuple(frozen["removed"]))
            names, details = _design(cols, basis, frozen["removed"], frozen["formulas"])
            if any(frozen[k] != v for k, v in details.items()):
                raise ValueError(f"{task}/{basis}/{method} feature eligibility changed after selection")
            alpha = frozen["alpha_ratio"]
            key = (tuple(names), alpha)
            if key not in fits:
                pred, coef = _lasso(cols, names, y, dev, [alpha])
                fits[key] = pred[:, 0], _active(names, coef[:, 0])
            predictions[f"{basis}_{method}"], active = fits[key]
            active_formulas = [c.removeprefix("formula/") for c in active if c.startswith("formula/")]
            metrics[method] = {k: v for k, v in details.items() if k not in {"columns", "formula_checks"}}
            metrics[method].update(
                selected_plan=frozen["selected_plan"],
                alpha_ratio=alpha,
                active_columns=active,
                n_active=len(active),
                active_formulas=active_formulas,
                n_active_formulas=len(active_formulas),
                active_inputs=_input_fields(active, frame.columns),
                n_columns_minus_baseline=len(names) - selected["bases"][basis]["methods"]["baseline"]["n_columns"],
            )
        bases[basis] = {"methods": metrics}
    replay, file, file_hash = _archive(task, output, frame.index[dev:], y[dev:], groups[dev:], predictions)
    for basis in BASES:
        metrics = bases[basis]["methods"]
        residual = replay[[f"{basis}_{m}" for m in metrics]].sub(replay.target, axis=0)
        residual.columns = list(metrics)
        losses = residual**2
        if not np.isfinite(losses.to_numpy()).all():
            raise ValueError("Every assigned row must have finite squared loss")
        for method in metrics:
            metrics[method].update(mse=float(losses[method].mean()), mae=float(residual[method].abs().mean()))
        if metrics["edit"]["selected_plan"] == "identity" and any(
            not np.array_equal(replay[f"{basis}_{m}"], replay[f"{basis}_baseline"]) for m in ("edit", "keep", "mask")
        ):
            raise ValueError("An identity edit must reproduce all predictions of its matched baseline")
        pairs = (
            (*PAIRS, ("edit", "backward"), ("backward", "edit"), ("backward", "baseline")) if basis == "raw" else PAIRS
        )
        bases[basis]["comparisons"] = _comparisons(losses, replay.group, pairs)
    return {
        "n_test": len(replay),
        "n_groups": int(replay.group.nunique()),
        "predictions_file": file,
        "predictions_sha256": file_hash,
        "attempts": selected["attempts"],
        "bases": bases,
    }


def score_test(cache, selection, output):
    receipt = read_json(selection)
    record = receipt["payload"]
    if (
        receipt["sha256"] != _digest(record)
        or record["schema"] != SCHEMA
        or set(record["tasks"]) != set(TASKS)
        or record["alpha_ratios"] != list(RATIOS)
        or record["seeds"] != list(SEEDS)
    ):
        raise ValueError("Invalid frozen edit selection receipt")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        tasks = {
            t: _score_task(t, load_domain(t, cache, include_test=True), record["tasks"][t], output) for t in TASKS
        }
    primary = tasks["seoul"]["bases"]["raw"]["comparisons"]["edit_vs_keep"]
    gain, lower = primary["gain"], primary["lower"]
    report = {
        "schema": SCHEMA,
        "selection_sha256": receipt["sha256"],
        "selection_file_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "primary": {
            "task": "seoul",
            "basis": "raw",
            "comparison": "edit_vs_keep",
            **primary,
            "material_win": gain is not None and lower is not None and gain >= 0.1 and lower > 0,
            "halved_mse": gain is not None and gain >= 0.5,
        },
        "tasks": tasks,
    }
    write_json(output / "scorecard.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for phase in ("validate", "test"):
        sub = commands.add_parser(phase)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--proposals" if phase == "validate" else "--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.cache, args.proposals, args.output)
    else:
        score_test(args.cache, args.selection, args.output)


if __name__ == "__main__":
    main()
