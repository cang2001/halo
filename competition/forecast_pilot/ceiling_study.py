"""Test frozen LLM feature sets against a strong classical ceiling on thirteen tasks, choices frozen on validation.

The ceiling adds forests, wider boosting, a neural network, kernel ridge, spline and polynomial Lasso, and an
equal-budget expression search (two sets of at most three formulas in the LLM grammar) to the earlier screens'
conventional candidates. ``validate`` writes a hashed lock; ``test`` refits only the locked choices.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.ceiling import (
    GRIDS,
    POLY_MAX_COLUMNS,
    basis_columns,
    classical_predictions,
    expression_pool,
)
from competition.forecast_pilot.domain_data import load_domain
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
from competition.forecast_pilot.suite_evaluation import _cluster_intervals, _direct, _gated, _gates

SUITE_TASKS = ("auto", "abalone", "wine", "forest", "power", "yacht", "building", "appliances", "traffic", "co2")
DOMAIN_TASKS = ("airfoil", "concrete", "bike")
TASKS = SUITE_TASKS + DOMAIN_TASKS
# Arms that count as Qwen for the primary Qwen decision; the suite and the earlier domain study named them differently.
QWEN_ARMS = {"qwen", "conditioned", "qwen_demo"}
BASES = ("raw", "full")
DRAWS = 10_000
SCHEMA = "classical_ceiling_v1"
PRIMARY = (("codex_policy", "strong_champion"), ("qwen_policy", "strong_champion"))
SECONDARY = (
    ("strong_champion", "classical_champion"),
    ("codex_plan", "search_plan"),
    ("qwen_plan", "search_plan"),
    ("search_policy", "classical_champion"),
    ("codex_policy", "classical_champion"),
    ("qwen_policy", "classical_champion"),
    ("codex_policy", "search_policy"),
    ("codex_plan", "strong_champion"),
    ("qwen_plan", "strong_champion"),
)


def load_task(task: str, suite_cache: Path, domain_cache: Path, *, include_test: bool):
    """Load one task through the loader its original study used."""
    if task in SUITE_TASKS:
        return load_suite(task, suite_cache, include_test=include_test)
    return load_domain(task, domain_cache, include_test=include_test)


def _naive_fields(task: str) -> list[str]:
    """Return the predeclared persistence and seasonal forecasts of a suite task; domain tasks had none."""
    return list(CARDS[task].get("naive", [])) if task in CARDS else []


def search_sets(cols: _Columns, frame, y_train) -> list[list[str]]:
    """Run the equal-budget expression search: up to three formulas beyond the raw span, then beyond the library."""
    pool = expression_pool(frame, cols.n, y_train, [cols.z[k] for k in cols.raw])
    names, _ = cols.proposal(cols.raw, pool)
    candidates = names[len(cols.raw) :]
    beyond_raw = cols.forward(y_train, candidates=candidates)
    beyond_full = cols.forward(y_train, candidates=candidates, base=cols.full)
    return [[v.removeprefix("formula/") for v in chosen] for chosen in (beyond_raw, beyond_full)]


def _select_task(task, data, bank, proposer="codex"):
    """Select every candidate on validation; ``proposer`` names the arm that fills the strong-proposer methods."""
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
                "validation_n_active": len(active),
                "validation_active_formulas": [v.removeprefix("formula/") for v in active if v.startswith("formula/")],
            }
        return {"kind": "lasso", **details, **fits[key]}

    candidates["raw"], candidates["full"] = tune("raw"), tune("full")
    rank = cols.forward(y[:n])
    prefixes = [tune("raw", rank[:k]) for k in range(len(rank) + 1)]
    candidates["greedy"] = prefixes[_first_min([v["validation_mse"] for v in prefixes])]
    mse = [float(np.square(_boost(cols, cols.raw, y, n, leaf) - y[n:]).mean()) for leaf in LEAVES]
    candidates["hgb"] = {"kind": "hgb", "max_leaf_nodes": LEAVES[_first_min(mse)], "validation_mse": min(mse)}
    naive = []
    for field in _naive_fields(task):
        naive.append(f"naive_{field}")
        candidates[naive[-1]] = {
            "kind": "naive",
            "field": field,
            "validation_mse": float(np.square(_direct(frame, field, n) - y[n:]).mean()),
        }
    old = [*naive, "raw", "greedy", "full", "hgb"]

    matrix = cols.matrix(cols.raw)
    skipped, strong = [], []
    for kind, grid in GRIDS.items():
        for i, params in enumerate(grid):
            cid = f"{kind}_{i}"
            if kind in ("poly", "spline"):
                size = basis_columns(kind, params, matrix, n)
                if size > POLY_MAX_COLUMNS:
                    skipped.append({"candidate": cid, "columns": size})
                    continue
                pred, converged = classical_predictions(kind, params, matrix, y, n, RATIOS, SEED)
                mse = np.square(pred - y[n:, None]).mean(axis=0)
                j = _first_min(mse)
                candidates[cid] = {"kind": kind, "params": params, "alpha_ratio": RATIOS[j], "columns": size}
                candidates[cid].update(validation_mse=float(mse[j]), converged=converged)
            else:
                pred, converged = classical_predictions(kind, params, matrix, y, n, RATIOS, SEED)
                mse = float(np.square(pred - y[n:]).mean())
                candidates[cid] = {"kind": kind, "params": params, "validation_mse": mse, "converged": converged}
            strong.append(cid)

    arms = {**bank, "search": search_sets(cols, frame, y[:n])}
    ids = {}
    for arm, sets in arms.items():
        if not isinstance(sets, list) or len(sets) != 2 or any(not isinstance(s, list) or len(s) > 3 for s in sets):
            raise ValueError(f"{task}/{arm} must supply two sets of at most three formulas")
        ids[arm] = []
        for set_id, formulas in enumerate(sets, start=1):
            for basis in BASES:
                cid = f"{arm}_{set_id}_{basis}"
                candidates[cid] = {"arm": arm, "set": set_id, **tune(basis, formulas=formulas)}
                ids[arm].append(cid)

    def choose(options):
        return options[_first_min([candidates[k]["validation_mse"] for k in options])]

    qwen = [cid for arm in arms if arm in QWEN_ARMS for cid in ids[arm]]
    methods = {"classical_champion": choose(old)}
    methods["strong_champion"] = choose([*old, *strong, *ids["search"]])
    methods["search_plan"], methods[f"{proposer}_plan"], methods["qwen_plan"] = (
        choose(ids["search"]),
        choose(ids[proposer]),
        choose(qwen),
    )
    methods["search_policy"] = choose([methods["classical_champion"], *ids["search"]])
    methods[f"{proposer}_policy"] = choose([methods["strong_champion"], *ids[proposer]])
    methods["qwen_policy"] = choose([methods["strong_champion"], *qwen])
    return {
        "pretest_sha256": sha,
        "n_train": n,
        "n_valid": dev - n,
        "n_train_groups": len(np.unique(groups[:n])),
        "n_valid_groups": len(np.unique(groups[n:])),
        "training_columns": {"raw": cols.raw, "full": cols.full},
        "search_sets": arms["search"],
        "skipped_candidates": skipped,
        "candidates": candidates,
        "methods": methods,
    }


def validate(suite_cache: Path, domain_cache: Path, suite_proposals: Path, domain_proposals: Path, output: Path):
    """Select every candidate and policy on validation only and write the hashed lock."""
    banks = {**read_json(domain_proposals), **read_json(suite_proposals)}
    if set(banks) != set(TASKS):
        raise ValueError("The ceiling study requires proposals for all thirteen tasks")
    with threadpool_limits(limits=1):
        tasks = {
            t: _select_task(t, load_task(t, suite_cache, domain_cache, include_test=False), banks[t]) for t in TASKS
        }
    record = {
        "schema": SCHEMA,
        "alpha_ratios": list(RATIOS),
        "grids": GRIDS,
        "poly_max_columns": POLY_MAX_COLUMNS,
        "draws": DRAWS,
        "seed": SEED,
        "family_size": len(TASKS),
        "proposals_sha256": {
            "suite": hashlib.sha256(suite_proposals.read_bytes()).hexdigest(),
            "domain": hashlib.sha256(domain_proposals.read_bytes()).hexdigest(),
        },
        "tasks": tasks,
    }
    receipt = {"sha256": _digest(record), "payload": record}
    write_json(output / "selection.json", receipt)
    return receipt


def _refit(task, frame, y, n, dev, lock):
    """Refit each locked candidate on train+valid and predict the test rows."""
    cols = _Columns(frame, n, task)
    if {"raw": cols.raw, "full": cols.full} != lock["training_columns"]:
        raise ValueError(f"{task} train-screened bases changed after selection")
    matrix = cols.matrix(cols.raw)
    predictions, details = {}, {}
    for cid in lock["methods"].values():
        c = lock["candidates"][cid]
        if cid not in predictions:
            kind, coefficients = c["kind"], {}
            if kind == "lasso":
                names, _ = _gated(cols, c["basis"], c.get("generic", []), c["formulas"])
                pred, coef = _lasso(cols, names, y, dev, [c["alpha_ratio"]])
                pred = pred[:, 0]
                coefficients = {
                    v.removeprefix("formula/"): float(b)
                    for v, b in zip(names, coef[:, 0], strict=True)
                    if v.startswith("formula/")
                }
            elif kind == "hgb":
                pred = _boost(cols, cols.raw, y, dev, c["max_leaf_nodes"])
            elif kind == "naive":
                pred = _direct(frame, c["field"], dev)
            else:
                pred, _ = classical_predictions(kind, c["params"], matrix, y, dev, [c.get("alpha_ratio", 1.0)], SEED)
                pred = pred[:, 0] if pred.ndim == 2 else pred
            predictions[cid] = pred
            details[cid] = {
                "kind": kind,
                "arm": c.get("arm"),
                "validation_mse": c["validation_mse"],
                "formula_coefficients": coefficients,
                "active_formulas": _active(list(coefficients), list(coefficients.values())),
            }
    return predictions, details


def _score_task(task, data, lock, output, family=None, proposer="codex"):
    """Refit the locked methods, score test rows and gate the strong proposer and Qwen against the ceiling."""
    frame, y, groups, n, dev, sha = _partition(data, True)
    if sha != lock["pretest_sha256"] or n != lock["n_train"] or dev - n != lock["n_valid"]:
        raise ValueError(f"{task} training or validation data changed after selection")
    predictions, details = _refit(task, frame, y, n, dev, lock)
    replay, filename, checksum = _archive(task, output, frame.index[dev:], y[dev:], groups[dev:], predictions)
    losses = replay[list(predictions)].sub(replay.target, axis=0) ** 2
    methods = lock["methods"]
    named = [tuple(alias.replace("codex", proposer) for alias in pair) for pair in (*PRIMARY, *SECONDARY)]
    pairs = [(methods[a], methods[b]) for a, b in named if methods[a] != methods[b]]
    intervals = _cluster_intervals(
        losses, replay.group, list(dict.fromkeys(pairs)), draws=DRAWS, seed=SEED, family=family or len(TASKS)
    )
    same = {"gain": 0.0, "percent": 0.0, "lower": 0.0, "upper": 0.0, "familywise_lower": 0.0, "familywise_upper": 0.0}
    comparisons = {f"{a}_vs_{b}": intervals.get((methods[a], methods[b]), same) for a, b in named}
    gates = {
        arm: _gates(
            comparisons[f"{arm}_policy_vs_strong_champion"],
            bool(details[methods[f"{arm}_policy"]]["arm"] and details[methods[f"{arm}_policy"]]["active_formulas"]),
        )
        for arm in (proposer, "qwen")
    }
    return {
        "n_test": len(replay),
        "n_groups": int(replay.group.nunique()),
        "methods": {
            alias: {"candidate": cid, **details[cid], "mse": float(losses[cid].mean())}
            for alias, cid in methods.items()
        },
        "comparisons": comparisons,
        "gates": gates,
        "predictions_file": filename,
        "predictions_sha256": checksum,
    }


def score_test(suite_cache: Path, domain_cache: Path, selection: Path, output: Path):
    """Refit the locked choices, score the test rows and compute paired whole-group intervals."""
    receipt = read_json(selection)
    record = receipt["payload"]
    if (
        receipt["sha256"] != _digest(record)
        or record["schema"] != SCHEMA
        or set(record["tasks"]) != set(TASKS)
        or record["alpha_ratios"] != list(RATIOS)
        or record["grids"] != GRIDS
        or (record["draws"], record["seed"], record["family_size"]) != (DRAWS, SEED, len(TASKS))
    ):
        raise ValueError("Invalid frozen classical-ceiling selection receipt")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        tasks = {
            t: _score_task(t, load_task(t, suite_cache, domain_cache, include_test=True), record["tasks"][t], output)
            for t in TASKS
        }
    summary = {
        arm: {k: sum(v["gates"][arm][k] for v in tasks.values()) for k in next(iter(tasks.values()))["gates"][arm]}
        for arm in ("codex", "qwen")
    }
    result = {
        "schema": SCHEMA,
        "selection_sha256": receipt["sha256"],
        "primary": [f"{a}_vs_{b}" for a, b in PRIMARY],
        "bonferroni_family_size": len(TASKS),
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
        sub.add_argument("--suite-cache", type=Path, required=True)
        sub.add_argument("--domain-cache", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if phase == "validate":
            sub.add_argument("--suite-proposals", type=Path, required=True)
            sub.add_argument("--domain-proposals", type=Path, required=True)
        else:
            sub.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.suite_cache, args.domain_cache, args.suite_proposals, args.domain_proposals, args.output)
    else:
        score_test(args.suite_cache, args.domain_cache, args.selection, args.output)


if __name__ == "__main__":
    main()
