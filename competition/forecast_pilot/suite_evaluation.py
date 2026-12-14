"""Select feature-construction policies against conventional regressors, then score frozen choices on ten tasks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.domain_evaluation import (
    LEAVES,
    RATIOS,
    SEED,
    _active,
    _boost,
    _Columns,
    _lasso,
    _partition,
)
from competition.forecast_pilot.edit_evaluation import _archive, _first_min
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.suite_data import CARDS, load_suite

TASKS = ("auto", "abalone", "wine", "forest", "power", "yacht", "building", "appliances", "traffic", "co2")
ARMS = ("qwen", "conditioned", "codex")
BASES = ("raw", "full")
DRAWS = 10_000
FAMILY = 10
SCHEMA = "practical_feature_suite_v1"
PRIMARY = "qwen_policy_vs_classical_champion"
PAIRS = (
    ("qwen_policy", "classical_champion"),
    ("codex_policy", "classical_champion"),
    ("codex_policy", "qwen_policy"),
    ("qwen_policy", "raw"),
    ("qwen_policy", "greedy"),
    ("qwen_policy", "hgb"),
    ("qwen_policy", "lasso_champion"),
    ("qwen_raw_policy", "raw"),
    ("qwen_lasso_policy", "lasso_champion"),
    ("qwen_lasso_policy", "greedy"),
    ("qwen_prompt_policy", "classical_champion"),
    ("conditioned_policy", "classical_champion"),
    ("conditioned_plan", "qwen_plan"),
    ("conditioned_policy", "qwen_prompt_policy"),
    ("qwen_submitted", "greedy"),
    ("qwen_submitted", "hgb"),
    ("qwen_submitted", "lasso_champion"),
    ("qwen_submitted", "classical_champion"),
    ("codex_plan", "classical_champion"),
    ("codex_plan", "qwen_submitted"),
    ("qwen_policy", "qwen_parent_basis"),
    ("codex_policy", "codex_parent_basis"),
    ("qwen_submitted", "qwen_submitted_parent"),
    ("hgb", "raw"),
    ("full", "raw"),
    ("greedy", "raw"),
)


def _direct(frame, name, n):
    if name not in frame:
        raise ValueError(f"Missing direct forecast source {name!r}")
    values = frame[name].to_numpy(dtype=float)
    observed = values[:n][np.isfinite(values[:n])]
    if not len(observed):
        raise ValueError(f"Direct forecast {name!r} has no observations before scoring")
    return np.where(np.isfinite(values[n:]), values[n:], np.median(observed))


def _gated(columns, basis, generic, formulas):
    base = (columns.raw if basis == "raw" else columns.full) + list(generic)
    if any(name not in columns.full for name in generic):
        raise ValueError("A frozen generic feature is absent from the training library")
    names, audit = columns.proposal(base, formulas)
    checks = [
        {"formula": row["formula"], "compiled": row["compiled"], "reason": row["reason"]} for row in audit["formulas"]
    ]
    return names, {
        "basis": basis,
        "generic": list(generic),
        "formulas": list(formulas),
        "formula_checks": checks,
        "n_compiled": audit["n_compiled"],
        "n_retained": audit["n_retained"],
        "n_columns": len(names),
        "columns_sha256": _digest(names),
    }


def _policies(candidates, naive):
    fixed = [*naive, "raw", "greedy", "full", "hgb"]
    chosen = {name: name for name in fixed}

    def choose(ids):
        return ids[_first_min([candidates[k]["validation_mse"] for k in ids])]

    chosen["classical_champion"] = classical = choose(fixed)
    chosen["lasso_champion"] = linear = choose(["raw", "greedy", "full"])
    arm_ids = {a: [k for k, c in candidates.items() if c.get("arm") == a] for a in ARMS}
    for arm, ids in arm_ids.items():
        chosen[f"{arm}_plan"] = choose(ids)
    qwen = arm_ids["qwen"] + arm_ids["conditioned"]
    chosen["qwen_submitted"] = choose(qwen)
    chosen["qwen_prompt_policy"] = choose([classical, *arm_ids["qwen"]])
    chosen["conditioned_policy"] = choose([classical, *arm_ids["conditioned"]])
    chosen["qwen_policy"] = choose([classical, *qwen])
    chosen["codex_policy"] = choose([classical, *arm_ids["codex"]])
    chosen["qwen_lasso_policy"] = choose([linear, *qwen])
    chosen["qwen_raw_policy"] = choose(["raw", *(k for k in qwen if candidates[k]["basis"] == "raw")])
    for policy, parent in (
        ("qwen_policy", "qwen_parent_basis"),
        ("codex_policy", "codex_parent_basis"),
        ("qwen_submitted", "qwen_submitted_parent"),
    ):
        origin = chosen[policy]
        chosen[parent] = candidates[origin]["basis"] if "arm" in candidates[origin] else origin
    return chosen


def _select_task(task, data, bank, naive_fields):
    if (
        not isinstance(bank, dict)
        or set(bank) != set(ARMS)
        or any(
            not isinstance(sets, list)
            or len(sets) != 2
            or any(not isinstance(plan, list) or len(plan) > 3 for plan in sets)
            for sets in bank.values()
        )
    ):
        raise ValueError("Each proposer must supply two sets of up to three expressions")
    frame, y, groups, n, dev, sha = _partition(data, False)
    cols = _Columns(frame, n, task)
    fits, candidates = {}, {}

    def tune(basis, generic=(), formulas=()):
        names, details = _gated(cols, basis, generic, formulas)
        key = tuple(names)
        if key not in fits:
            pred, coef = _lasso(cols, names, y, n, RATIOS)
            mse = np.square(pred - y[n:, None]).mean(axis=0)
            i = _first_min(mse)
            active = _active(names, coef[:, i])
            fits[key] = {
                "alpha_ratio": RATIOS[i],
                "validation_mse": float(mse[i]),
                "mse_by_ratio": mse.tolist(),
                "validation_n_active": len(active),
                "validation_active_formulas": [v.removeprefix("formula/") for v in active if v.startswith("formula/")],
            }
        return {"kind": "lasso", **details, **fits[key]}

    candidates["raw"], candidates["full"] = tune("raw"), tune("full")
    rank = cols.forward(y[:n])
    prefixes = [tune("raw", rank[:k]) for k in range(len(rank) + 1)]
    prefix_scores = [v["validation_mse"] for v in prefixes]
    candidates["greedy"] = prefixes[_first_min(prefix_scores)]
    mse = [float(np.square(_boost(cols, cols.raw, y, n, leaf) - y[n:]).mean()) for leaf in LEAVES]
    i = _first_min(mse)
    candidates["hgb"] = {
        "kind": "hgb",
        "basis": "raw",
        "max_leaf_nodes": LEAVES[i],
        "validation_mse": mse[i],
        "mse_by_leaves": mse,
        "columns_sha256": _digest(cols.raw),
        "n_columns": len(cols.raw),
    }
    naive = []
    for field in naive_fields:
        name = f"naive_{field}"
        if name in candidates:
            raise ValueError(f"Duplicate direct forecast {field!r}")
        naive.append(name)
        candidates[name] = {
            "kind": "naive",
            "field": field,
            "n_columns": 1,
            "validation_mse": float(np.square(_direct(frame, field, n) - y[n:]).mean()),
        }
    for arm in ARMS:
        for basis in BASES:
            for set_id, formulas in enumerate(bank[arm]):
                label = (1, 2)[set_id] if arm == "codex" else (17, 83)[set_id]
                candidates[f"{arm}_{label}_{basis}"] = {"arm": arm, "set": label, **tune(basis, formulas=formulas)}
    return {
        "pretest_sha256": sha,
        "n_train": n,
        "n_valid": dev - n,
        "n_train_groups": len(np.unique(groups[:n])),
        "n_valid_groups": len(np.unique(groups[n:])),
        "source_fields": list(frame),
        "source_fields_sha256": _digest(list(frame)),
        "training_columns": {"raw": cols.raw, "full": cols.full},
        "training_screen_sha256": _digest({"raw": cols.raw, "full": cols.full}),
        "forward_order": rank,
        "prefix_mse": prefix_scores,
        "candidates": candidates,
        "methods": _policies(candidates, naive),
    }


def validate(cache, proposals, output):
    bank = read_json(proposals)
    if not isinstance(bank, dict) or set(bank) != set(TASKS):
        raise ValueError("The frozen proposal panel requires all ten tasks")
    with threadpool_limits(limits=1):
        tasks = {
            t: _select_task(t, load_suite(t, cache, include_test=False), bank[t], CARDS[t]["naive"]) for t in TASKS
        }
    record = {
        "schema": SCHEMA,
        "alpha_ratios": list(RATIOS),
        "tree_leaves": list(LEAVES),
        "draws": DRAWS,
        "seed": SEED,
        "family_size": FAMILY,
        "proposals_sha256": hashlib.sha256(proposals.read_bytes()).hexdigest(),
        "tasks": tasks,
    }
    receipt = {"sha256": _digest(record), "payload": record}
    write_json(output / "selection.json", receipt)
    return receipt


def _cluster_intervals(losses, groups, pairs, *, draws=DRAWS, seed=SEED, family=FAMILY):
    """Compute row-weighted relative MSE gains using the same uniform whole-cluster draws for each pair."""
    names = list(losses)
    groups = np.asarray(groups)
    if (
        not len(losses)
        or groups.shape != (len(losses),)
        or pd.isna(groups).any()
        or not np.isfinite(losses.to_numpy()).all()
        or (losses.to_numpy() < 0).any()
    ):
        raise ValueError("Paired intervals require finite squared losses on all rows and clusters")
    grouped = losses.groupby(groups, sort=False).sum().to_numpy(dtype=float)
    n = len(grouped)
    observed = grouped.sum(axis=0)
    boot = np.empty((draws, len(names)))
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 128):
        size = min(draws - start, 128)
        sample = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
        weights = np.bincount(sample.ravel(), minlength=n * size).reshape(size, n)
        boot[start : start + size] = weights @ grouped
    stats = {}
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        keep = boot[:, j] > 0
        estimate = float(1 - observed[i] / observed[j]) if observed[j] > 0 else None
        low, high, bonf_low, bonf_high = [None] * 4
        if n >= 2 and keep.any():
            alpha = 0.05 / family
            low, high, bonf_low, bonf_high = np.quantile(
                1 - boot[keep, i] / boot[keep, j], [0.025, 0.975, alpha / 2, 1 - alpha / 2]
            ).tolist()
        stats[(a, b)] = {
            "gain": estimate,
            "percent": None if estimate is None else estimate * 100,
            "lower": low,
            "upper": high,
            "familywise_lower": bonf_low,
            "familywise_upper": bonf_high,
            "undefined_draws": int((~keep).sum()),
        }
    return stats


def _fit_selected(task, frame, y, n, dev, lock):
    cols = _Columns(frame, n, task)
    if (
        lock["training_columns"] != {"raw": cols.raw, "full": cols.full}
        or _digest(lock["training_columns"]) != lock["training_screen_sha256"]
        or _digest(list(frame)) != lock["source_fields_sha256"]
    ):
        raise ValueError(f"{task} train-screened bases or input identifiers changed")
    fits, methods, predictions, representatives = {}, {}, {}, {}
    for alias, candidate_id in lock["methods"].items():
        c = lock["candidates"][candidate_id]
        kind = c["kind"]
        if kind == "lasso":
            names, details = _gated(cols, c["basis"], c["generic"], c["formulas"])
            if any(c[k] != v for k, v in details.items()):
                raise ValueError(f"{task}/{candidate_id} formula eligibility changed after validation")
            key = (kind, tuple(names), c["alpha_ratio"])
            if key not in fits:
                pred, coefs = _lasso(cols, names, y, dev, [c["alpha_ratio"]])
                active = _active(names, coefs[:, 0])
                fits[key] = (
                    pred[:, 0],
                    len(active),
                    {
                        v.removeprefix("formula/"): float(beta)
                        for v, beta in zip(names, coefs[:, 0], strict=True)
                        if v.startswith("formula/")
                    },
                    alias,
                )
        elif kind == "hgb":
            key = (kind, c["max_leaf_nodes"])
            if key not in fits:
                fits[key] = _boost(cols, cols.raw, y, dev, c["max_leaf_nodes"]), None, {}, alias
        elif kind == "naive":
            key = (kind, c["field"])
            if key not in fits:
                fits[key] = _direct(frame, c["field"], dev), None, {}, alias
        else:
            raise ValueError(f"Unexpected locked model kind {kind!r}")
        predictions[alias], active_count, formula_coefficients, representatives[alias] = fits[key]
        active_formulas = _active(formula_coefficients, formula_coefficients.values())
        methods[alias] = {
            "candidate": candidate_id,
            "kind": kind,
            "basis": c.get("basis"),
            "arm": c.get("arm"),
            "set": c.get("set"),
            "alpha_ratio": c.get("alpha_ratio"),
            "max_leaf_nodes": c.get("max_leaf_nodes"),
            "naive_field": c.get("field"),
            "validation_mse": c["validation_mse"],
            "n_columns": c["n_columns"],
            "n_compiled_formulas": c.get("n_compiled", 0),
            "n_retained_formulas": c.get("n_retained", 0),
            "n_active": active_count,
            "formula_coefficients": formula_coefficients,
            "active_formulas": active_formulas,
            "has_active_proposed_formula": bool(c.get("arm") and active_formulas),
        }
        if alias.endswith("_policy"):
            methods[alias]["used_classical_fallback"] = "arm" not in c
    return predictions, methods, representatives


def _gates(comparison, active):
    gain, lower, family_lower = comparison["gain"], comparison["lower"], comparison["familywise_lower"]
    material = gain is not None and gain >= 0.10
    pointwise = lower is not None and lower > 0
    familywise = family_lower is not None and family_lower > 0
    return {
        "active_proposed_formula": active,
        "point_gain_positive": gain is not None and gain > 0,
        "gain_at_least_10pct": material,
        "lower_95_positive": pointwise,
        "familywise_lower_positive": familywise,
        "material_at_95": material and pointwise and active,
        "viable": material and familywise and active,
        "halved_mse": gain is not None and gain >= 0.5,
    }


def _score_task(task, data, lock, output):
    frame, y, groups, n, dev, sha = _partition(data, True)
    if sha != lock["pretest_sha256"] or n != lock["n_train"] or dev - n != lock["n_valid"]:
        raise ValueError(f"{task} training or validation data changed after selection")
    predictions, methods, reps = _fit_selected(task, frame, y, n, dev, lock)
    replay, filename, checksum = _archive(task, output, frame.index[dev:], y[dev:], groups[dev:], predictions)
    residual = replay[list(methods)].sub(replay.target, axis=0)
    losses = residual**2
    for alias, stats in methods.items():
        stats.update(mse=float(losses[alias].mean()), mae=float(residual[alias].abs().mean()))
    unique = list(dict.fromkeys(reps.values()))
    pairs = [(reps[a], reps[b]) for a, b in PAIRS]
    intervals = _cluster_intervals(losses[unique], replay.group, list(dict.fromkeys(pairs)))
    comparisons = {f"{a}_vs_{b}": intervals[(reps[a], reps[b])] for a, b in PAIRS}
    gates = {
        arm: _gates(
            comparisons[f"{arm}_policy_vs_classical_champion"], methods[f"{arm}_policy"]["has_active_proposed_formula"]
        )
        for arm in ("qwen", "codex")
    }
    return {
        "n_test": len(replay),
        "n_groups": int(replay.group.nunique()),
        "methods": methods,
        "comparisons": comparisons,
        "gates": gates,
        "predictions_file": filename,
        "predictions_sha256": checksum,
    }


def score_test(cache, selection, output):
    receipt = read_json(selection)
    record = receipt["payload"]
    if (
        receipt["sha256"] != _digest(record)
        or record["schema"] != SCHEMA
        or set(record["tasks"]) != set(TASKS)
        or record["alpha_ratios"] != list(RATIOS)
        or record["tree_leaves"] != list(LEAVES)
        or (record["draws"], record["seed"], record["family_size"]) != (DRAWS, SEED, FAMILY)
    ):
        raise ValueError("Invalid frozen practical-suite selection receipt")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        tasks = {t: _score_task(t, load_suite(t, cache, include_test=True), record["tasks"][t], output) for t in TASKS}
    summary = {}
    for arm in ("qwen", "codex"):
        rows = [v["gates"][arm] for v in tasks.values()]
        summary[arm] = {
            "tasks": len(rows),
            "fallback_tasks": sum(v["methods"][f"{arm}_policy"]["used_classical_fallback"] for v in tasks.values()),
            **{k: sum(r[k] for r in rows) for k in rows[0]},
        }
    result = {
        "schema": SCHEMA,
        "selection_sha256": receipt["sha256"],
        "selection_file_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "bonferroni_family_size": FAMILY,
        "primary_family": list(TASKS),
        "secondary_intervals_exploratory": True,
        "primary": PRIMARY,
        "summary": summary,
        "tasks": tasks,
    }
    write_json(output / "scorecard.json", result)
    return result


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
