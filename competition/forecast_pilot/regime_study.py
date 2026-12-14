"""Measure where frozen LLM features help: smaller training sets and splits that extrapolate along one input.

``curves`` keeps validation and test fixed and refits the classical-ceiling selection on random subsets of the
training groups. ``ranges`` reassigns rows by one predeclared physical input so test lies beyond training.
Both reuse the ceiling study's candidates, policies and paired whole-group intervals.
"""

import argparse
import hashlib
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.ceiling_study import _score_task, _select_task, load_task
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.pilot import read_json, write_json

logger = logging.getLogger(__name__)
# Grouped tasks only: subsampling or re-splitting a rolling forecast would change what each origin may see.
GROUPED = ("auto", "abalone", "wine", "forest", "power", "yacht", "building", "airfoil", "concrete")
FRACTIONS = (0.1, 0.25, 0.5)
REPEATS = 10
SEED = 20261208
# The input each range split extrapolates along, chosen for its physical role before any range split was scored.
RANGE_AXES = {
    "auto": "year",
    "abalone": "shell",
    "wine": "alcohol",
    "forest": "temp",
    "power": "temp",
    "yacht": "froude",
    "building": "compact",
    "airfoil": "frequency",
    "concrete": "age",
}
REPORTED = (
    "classical_champion",
    "strong_champion",
    "search_plan",
    "codex_plan",
    "qwen_plan",
    "codex_policy",
    "qwen_policy",
)


def subsample_training(data: DomainData, fraction: float, seed: int) -> DomainData:
    """Keep a random share of the training groups (at least two) and every validation and test row."""
    split, groups = np.asarray(data.split), np.asarray(data.groups)
    train_groups = np.unique(groups[split == "train"])
    keep_count = max(2, int(round(fraction * len(train_groups))))
    kept = np.random.default_rng(seed).choice(train_groups, size=keep_count, replace=False)
    keep = (split != "train") | np.isin(groups, kept)
    return DomainData(data.features[keep], data.target[keep], split[keep], groups[keep])


def range_split(data: DomainData, axis: str) -> DomainData:
    """Assign the lowest 60% of rows on ``axis`` to training, the next 20% to validation and the rest to test.

    Rows sharing an axis value share a partition, so each boundary moves up to the end of its tie.
    Groups keep their original identifiers for the bootstrap.
    """
    values = data.features[axis].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Range axis {axis!r} has a missing value")
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(len(values))
    split = np.full(len(values), "test", dtype=object)
    for label, share in (("valid", 0.8), ("train", 0.6)):
        cut = values[order][int(np.ceil(share * len(values))) - 1]
        split[values <= cut] = label
    labels = set(split)
    if labels != {"train", "valid", "test"}:
        raise ValueError(f"Range axis {axis!r} leaves an empty partition: {sorted(labels)}")
    return DomainData(data.features, data.target, split.astype(str), np.asarray(data.groups))


def _summary(result: dict) -> dict:
    """Keep the test MSE of each reported policy and the primary comparisons."""
    return {
        "n_test": result["n_test"],
        "n_groups": result["n_groups"],
        "mse": {k: result["methods"][k]["mse"] for k in REPORTED},
        "candidates": {k: result["methods"][k]["candidate"] for k in REPORTED},
        "comparisons": result["comparisons"],
        "gates": result["gates"],
    }


def _run_one(job):
    """Select on validation and score test for one (task, variant); runs in a worker process."""
    task, variant, suite_cache, domain_cache, bank, output, family = job
    with threadpool_limits(limits=1):
        full = load_task(task, suite_cache, domain_cache, include_test=True)
        if variant[0] == "curve":
            _, fraction, rep = variant
            data = subsample_training(full, fraction, SEED + rep)
        else:
            data = range_split(full, RANGE_AXES[task])
        # Selection sees only training and validation rows of the reassigned data.
        keep = np.asarray(data.split) != "test"
        development = DomainData(
            data.features[keep], data.target[keep], np.asarray(data.split)[keep], np.asarray(data.groups)[keep]
        )
        lock = _select_task(task, development, bank)
        directory = Path(output) / task / "-".join(map(str, variant))
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "selection.json", {"sha256": _digest(lock), "payload": lock})
        result = _score_task(task, data, lock, directory, family=family)
    return task, variant, {"n_train": lock["n_train"], "n_train_groups": lock["n_train_groups"], **_summary(result)}


def run(
    kind: str,
    suite_cache: Path,
    domain_cache: Path,
    suite_proposals: Path,
    domain_proposals: Path,
    output: Path,
    workers: int,
):
    """Run every variant of one study and write a combined scorecard."""
    banks = {**read_json(domain_proposals), **read_json(suite_proposals)}
    variants = [("curve", f, r) for f in FRACTIONS for r in range(REPEATS)] if kind == "curves" else [("range",)]
    jobs = [(t, v, suite_cache, domain_cache, banks[t], str(output), len(GROUPED)) for t in GROUPED for v in variants]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, variant, summary in pool.map(_run_one, jobs):
            results.setdefault(task, {})["-".join(map(str, variant))] = summary
            logger.info("finished %s %s", task, variant)
    record = {
        "schema": f"feature_regimes_{kind}_v1",
        "tasks": list(GROUPED),
        "fractions": list(FRACTIONS) if kind == "curves" else None,
        "repeats": REPEATS if kind == "curves" else None,
        "seed": SEED,
        "range_axes": RANGE_AXES if kind == "ranges" else None,
        "proposals_sha256": {
            "suite": hashlib.sha256(suite_proposals.read_bytes()).hexdigest(),
            "domain": hashlib.sha256(domain_proposals.read_bytes()).hexdigest(),
        },
        "results": results,
    }
    write_json(output / "scorecard.json", record)
    return record


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("curves", "ranges"))
    parser.add_argument("--suite-cache", type=Path, required=True)
    parser.add_argument("--domain-cache", type=Path, required=True)
    parser.add_argument("--suite-proposals", type=Path, required=True)
    parser.add_argument("--domain-proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(
        args.kind,
        args.suite_cache,
        args.domain_cache,
        args.suite_proposals,
        args.domain_proposals,
        args.output,
        args.workers,
    )


if __name__ == "__main__":
    main()
