"""Continuous complete-equation rewards with task and row holdouts kept separate."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import numpy as np

from competition.symbolic_regression import equations, matrix_tasks

RELATIVE_TOLERANCE = 0.01
RELATIVE_FLOOR_RMS = 0.001
ABSOLUTE_FLOOR = 1e-12


def invalid_result(task_partition: str, status: str, error: str) -> dict:
    return {
        "task_partition": task_partition,
        "valid": False,
        "status": status,
        "error": error,
        "expression": None,
        "structural_key": None,
        "constants": {},
        "complexity": None,
        "train_nmse": None,
        "valid_nmse": None,
        "reward_nmse": None,
        "reward": 0.0,
        "coverage_1pct": 0.0,
        "relative_error_floor": None,
        "fit": None,
    }


def coverage_metrics(predictions, targets, fitting_targets) -> dict:
    """Report stabilized 1% relative error, with a floor determined only from fitting targets."""
    prediction, target, fit_y = (
        np.asarray(values, dtype=np.float64) for values in (predictions, targets, fitting_targets)
    )
    if prediction.shape != target.shape or target.ndim != 1 or not len(target) or not len(fit_y):
        raise ValueError("Coverage requires nonempty matching prediction/target vectors")
    if not all(np.isfinite(values).all() for values in (prediction, target, fit_y)):
        raise ValueError("Coverage inputs must be finite")
    rms = float(np.sqrt(np.mean(np.square(fit_y))))
    floor = max(RELATIVE_FLOOR_RMS * rms, ABSOLUTE_FLOOR)
    errors = np.abs(prediction - target)
    thresholds = RELATIVE_TOLERANCE * np.maximum(np.abs(target), floor)
    return {
        "coverage_1pct": float(np.mean(errors <= thresholds)),
        "relative_error_floor": floor,
        "coverage_rule": "abs(error)<=0.01*max(abs(y),0.001*RMS(y_fit),1e-12)",
        "n_rows": len(target),
    }


def score_candidate(completion: str, task: dict, task_partition: str, *, for_training: bool = True) -> dict:
    """Fit only visible rows; rank by hidden valid rows, never evaluate row-level test labels.

    Reward=max(0,1/(1+valid_NMSE)-0.001*AST_nodes). The legacy fitter normalizes
    by fitting-target variance and searches only the explicitly proposed c0..c5.
    The stabilized coverage metric is diagnostic and is not part of the reward.
    """
    if task_partition not in matrix_tasks.PARTITIONS:
        raise ValueError("Unknown task partition")
    if for_training and task_partition != "train":
        raise ValueError("Task validation and held-out tasks cannot enter GRPO rewards")
    try:
        expression = equations.parse_completion(completion)
    except (ValueError, TypeError, RecursionError) as error:
        return invalid_result(task_partition, "invalid_completion", str(error))
    fit = equations.fit_expression(expression, task)
    if not fit["valid"]:
        return {
            **invalid_result(task_partition, "invalid_expression", fit.get("error", "Invalid equation")),
            "expression": expression,
            "structural_key": fit["structural_key"],
            "complexity": fit["complexity"],
        }
    metrics = equations.evaluate_expression(fit, task, split="valid")
    split = np.asarray(task["split"])
    coverage = coverage_metrics(metrics["predictions"], task["y"][split == "valid"], task["y"][split == "train"])
    return {
        "task_partition": task_partition,
        "valid": True,
        "status": fit["status"],
        "expression": fit["expression"],
        "structural_key": fit["structural_key"],
        "constants": fit["constants"],
        "complexity": fit["complexity"],
        "train_nmse": fit["train_nmse"],
        "valid_nmse": fit["valid_nmse"],
        "reward_nmse": fit["valid_nmse"],
        "reward": fit["reward"],
        **coverage,
        "fit": fit,
    }


def group_diagnostics(records: list[dict], task_ids: list[str], group_size: int = 8) -> dict:
    """Summarize complete GRPO groups; count invalid samples instead of discarding them."""
    if group_size < 1 or len(records) != len(task_ids) or not records or len(records) % group_size:
        raise ValueError("Diagnostics require complete, equally sized groups")
    variances, unique = [], []
    for start in range(0, len(records), group_size):
        group = records[start : start + group_size]
        if len(set(task_ids[start : start + group_size])) != 1:
            raise ValueError("GRPO groups must contain samples of one matrix task")
        rewards = [float(row["reward"]) for row in group]
        if not np.isfinite(rewards).all():
            raise ValueError("Rewards must be finite")
        variances.append(float(np.var(rewards)))
        unique.append(len({row["structural_key"] for row in group if row["valid"]}))
    return {
        "samples": len(records),
        "groups": len(variances),
        "valid_fraction": float(np.mean([row["valid"] for row in records])),
        "nonzero_reward_fraction": float(np.mean([row["reward"] > 0 for row in records])),
        "mean_reward": float(np.mean([row["reward"] for row in records])),
        "mean_group_reward_variance": float(np.mean(variances)),
        "nonzero_variance_group_fraction": float(np.mean(np.asarray(variances) > 1e-12)),
        "unique_valid_structures_per_group": unique,
    }


class MatrixReward:
    """Load frozen anonymous tasks; reject task holdouts before executing any training reward."""

    def __init__(self, root: Path, cache_size: int = 4096):
        if cache_size < 1:
            raise ValueError("Reward cache size must be positive")
        self.root = Path(root)
        self.manifest = matrix_tasks.load_manifest(self.root)
        self.entries = {entry["id"]: entry for entry in self.manifest["tasks"]}
        self.tasks = {}
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.last_records = []

    def _task(self, task_id: str) -> dict:
        if task_id not in self.entries:
            raise ValueError(f"Unknown matrix task: {task_id}")
        if task_id not in self.tasks:
            self.tasks[task_id] = matrix_tasks.load_matrix_task(self.root, task_id, manifest=self.manifest)
        return self.tasks[task_id]

    def score(self, completion: str, task_id: str, *, for_training: bool = True) -> dict:
        if task_id not in self.entries:
            raise ValueError(f"Unknown matrix task: {task_id}")
        partition = self.entries[task_id]["task_partition"]
        if for_training and partition != "train":
            raise ValueError("Task validation and held-out tasks cannot enter GRPO rewards")
        # Cache repeated sampled structures without changing their reward or their group membership.
        try:
            expression = equations.parse_completion(completion)
            key = (task_id, equations.formula_key(expression))
        except (ValueError, TypeError, RecursionError) as error:
            return {"task_id": task_id, **invalid_result(partition, "invalid_completion", str(error))}
        if key in self.cache:
            self.cache.move_to_end(key)
            result = deepcopy(self.cache[key])
            result["expression"] = expression
            if result["fit"] is not None:
                result["fit"]["expression"] = expression
            return result
        result = {
            "task_id": task_id,
            **score_candidate(completion, self._task(task_id), partition, for_training=for_training),
        }
        if result["fit"] is not None:
            result["fit"]["matrix_task_id"] = task_id
        self.cache[key] = deepcopy(result)
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

    def evaluate_fitted(self, fit: dict, task_id: str, split: str = "test") -> dict:
        """Explicit post-selection evaluation of a frozen fitted equation; never refit constants."""
        if fit.get("matrix_task_id") != task_id:
            raise ValueError("Fitted equation belongs to another matrix task")
        task = self._task(task_id)
        metrics = equations.evaluate_expression(fit, task, split=split)
        rows = np.asarray(task["split"])
        coverage = coverage_metrics(metrics["predictions"], task["y"][rows == split], task["y"][rows == "train"])
        return {"task_id": task_id, **metrics, **coverage}

    def __call__(
        self, completions: list, task_id: list[str], task_partition: list[str] | None = None, **kwargs
    ) -> list[float]:
        if len(completions) != len(task_id) or (task_partition is not None and len(task_partition) != len(task_id)):
            raise ValueError("Reward completion and task columns disagree")
        records = []
        for index, (completion, identifier) in enumerate(zip(completions, task_id, strict=True)):
            if identifier not in self.entries:
                raise ValueError(f"Unknown matrix task: {identifier}")
            if task_partition is not None and task_partition[index] != self.entries[identifier]["task_partition"]:
                raise ValueError("Reward task partition differs from its frozen manifest")
            if isinstance(completion, list):
                completion = (
                    completion[0].get("content") if len(completion) == 1 and isinstance(completion[0], dict) else None
                )
            records.append(self.score(completion, identifier, for_training=True))
        self.last_records = records
        return [record["reward"] for record in records]
