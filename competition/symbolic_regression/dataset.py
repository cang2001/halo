"""Export frozen regression tasks and render prompts containing only their fitting rows."""

import argparse
import csv
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot import law_tasks, law_training
from competition.forecast_pilot.domain_data import DomainData

logger = logging.getLogger(__name__)

TASK_SCHEMA = "symbolic-regression-task-v1"
DATASET_SCHEMA = "symbolic-regression-dataset-v1"
BASELINE_SCHEMA = "symbolic-regression-baseline-v1"
SYSTEM = (
    "Infer one mathematical expression that predicts y from the supplied numerical dataset. "
    'Return only a JSON object with one string field: {"expression":"..."}. '
    "Use the displayed variable aliases x0, x1, and so on. Allowed operators are +, -, *, / and parentheses. "
    "Allowed one-argument functions are sq, sqrt, exp, log, abs, pos, sin, cos. "
    "Do not use **, comparisons, indexing, assignments, or other functions. "
    "Numeric literals must have absolute value at most 10000. "
    "You may use up to six free scalar coefficients named c0 through c5; their values will be fitted "
    "automatically using only the fitting rows. Repeating a coefficient name shares its value. "
    "Return the complete prediction expression, including any needed intercept or output scale; "
    "no extra linear regression is applied to your expression. "
    "The expression must be ASCII, at most 512 characters and 63 expression-tree nodes, with depth at most 12. "
    "Protected arithmetic is defined as follows: a/b divides by sign-preserving max(abs(b),1e-6), "
    "with a zero denominator treated as positive; log(a)=ln(max(a,1e-6)); "
    "sqrt(a)=sqrt(max(a,0)); exp(a)=exp(clip(a,-30,30)); pos(a)=max(a,0); sq(a)=a*a. "
    "Other listed functions have their usual meanings. Prefer a compact expression supported by the data."
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _calibration_tasks() -> list[dict]:
    x = np.linspace(-2.0, 2.0, 64, dtype=np.float64)
    permutation = np.random.default_rng(20261213).permutation(len(x))
    split = np.full(len(x), "test", dtype="<U5")
    split[permutation[:32]] = "train"
    split[permutation[32:48]] = "valid"
    cases = (
        ("linear", 2 * x + 1, "2*x+1"),
        ("quadratic", 3 * x * x + 0.5, "3*x*x+0.5"),
        ("sine", np.sin(2 * x), "sin(2*x)"),
    )
    return [
        {
            "id": f"calibration/{name}",
            "family": "calibration",
            "card": {
                "title": "Numerical calibration dataset",
                "description": "Predict the numerical response from the supplied observations.",
                "inputs": {"x": "dimensionless input"},
            },
            "axis": "x",
            "reference": reference,
            "data": DomainData(pd.DataFrame({"x": x.copy()}), pd.Series(y), split.copy(), np.arange(len(x))),
        }
        for name, y, reference in cases
    ]


def _metadata(task: dict, slug: str, partition: str) -> dict:
    data = task["data"]
    x = data.features.to_numpy(dtype=np.float64)
    y = data.target.to_numpy(dtype=np.float64)
    fitting = np.asarray(data.split) == "train"
    if not fitting.any() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Task {task['id']} must have finite data and fitting rows")
    feature_scales = np.max(np.abs(x[fitting]), axis=0)
    feature_scales[feature_scales == 0] = 1.0
    y_scale = float(np.max(np.abs(y[fitting]))) or 1.0
    names = list(data.features.columns)
    aliases = [f"x{i}" for i in range(len(names))]
    return {
        "schema": TASK_SCHEMA,
        "id": task["id"],
        "slug": slug,
        "family": task["family"],
        "task_partition": partition,
        "feature_names": names,
        "feature_aliases": aliases,
        "feature_scales": feature_scales.tolist(),
        "y_scale": y_scale,
        "input_meanings": {alias: task["card"]["inputs"][name] for alias, name in zip(aliases, names, strict=True)},
        "title": task["card"]["title"],
        "description": task["card"]["description"],
    }


def load_task(directory: Path) -> dict:
    """Load full-precision arrays and normalize by the task's fitting-only scale factors."""
    directory = Path(directory)
    metadata = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    if metadata["schema"] != TASK_SCHEMA:
        raise ValueError(f"Unsupported task schema {metadata['schema']!r}")
    x = np.load(directory / "X.npy", allow_pickle=False)
    y = np.load(directory / "y.npy", allow_pickle=False)
    split = np.load(directory / "row_split.npy", allow_pickle=False)
    scales = np.asarray(metadata["feature_scales"], dtype=np.float64)
    y_scale = metadata["y_scale"]
    if x.ndim != 2 or y.shape != (len(x),) or split.shape != y.shape:
        raise ValueError("Task arrays have incompatible shapes")
    if scales.shape != (x.shape[1],) or len(metadata["feature_aliases"]) != x.shape[1]:
        raise ValueError("Task columns and feature scales disagree")
    if not np.isfinite(scales).all() or (scales <= 0).any() or not np.isfinite(y_scale) or y_scale <= 0:
        raise ValueError("Task scales must be finite and positive")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Task arrays must be finite")
    if set(split) != {"train", "valid", "test"}:
        raise ValueError("Task row split must contain train, valid, and test")
    return {"metadata": metadata, "X": x / scales, "y": y / y_scale, "split": split}


def build_messages(task: dict) -> list[dict]:
    """Render all fitting observations; validation and test rows never enter the prompt."""
    metadata = task["metadata"]
    aliases = metadata["feature_aliases"]
    lines = [
        metadata["title"],
        metadata["description"],
        "The table uses scale-only normalization, without centering. All scale factors use fitting rows only.",
        "The expression must predict the normalized table target y. Original meanings and scaling:",
    ]
    for alias, name, scale in zip(aliases, metadata["feature_names"], metadata["feature_scales"], strict=True):
        lines.append(
            f"{alias} = {name} / {scale:.17g}; {name}: {metadata['input_meanings'][alias]} "
            "(the divisor has the original input's units, so the table value is dimensionless)."
        )
    lines.extend(
        [
            f"y = original target / {metadata['y_scale']:.17g}; the divisor uses the original target's units.",
            "Every fitting row follows as CSV. Values are rounded to six significant digits for display; "
            "coefficient fitting uses the original full-precision values.",
            ",".join([*aliases, "y"]),
        ]
    )
    fitting = np.asarray(task["split"]) == "train"
    for row, y in zip(task["X"][fitting], task["y"][fitting], strict=True):
        lines.append(",".join(f"{value:.6g}" for value in [*row, y]))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def _export_task(output: Path, task: dict, slug: str, partition: str) -> dict:
    directory = output / slug
    directory.mkdir()
    metadata = _metadata(task, slug, partition)
    data = task["data"]
    x = data.features.to_numpy(dtype=np.float64)
    y = data.target.to_numpy(dtype=np.float64)
    split = np.asarray(data.split, dtype="<U5")
    np.save(directory / "X.npy", x, allow_pickle=False)
    np.save(directory / "y.npy", y, allow_pickle=False)
    np.save(directory / "row_split.npy", split, allow_pickle=False)
    with (directory / "data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*metadata["feature_names"], "y", "row_split"])
        for values, target, label in zip(x, y, split, strict=True):
            writer.writerow([*(format(value, ".17g") for value in values), format(target, ".17g"), label])
    _write_json(directory / "task.json", metadata)
    _write_json(
        directory / "oracle.json",
        {
            "id": task["id"],
            "reference_expression": task["reference"],
            "reference_space": "raw input names and unnormalized target",
            "note": "Law-family references may use nominal constants rather than the sampled constants.",
            "range_axis": task["axis"],
        },
    )
    messages = build_messages(load_task(directory))
    _write_json(directory / "messages.json", messages)
    (directory / "prompt.txt").write_text(
        "\n\n".join(f"{message['role'].upper()}\n{message['content']}" for message in messages) + "\n",
        encoding="utf-8",
    )
    return {
        "slug": slug,
        "id": task["id"],
        "family": task["family"],
        "task_partition": partition,
        "path": slug,
        "hashes": {path.name: _digest(path) for path in sorted(directory.iterdir())},
    }


def export_dataset(output: Path) -> dict:
    """Export frozen law tasks and calibration tasks to a new directory outside the checkout."""
    output = Path(output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose an output directory outside the checkout")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    training = law_tasks.build_tasks(law_tasks.training_families(), law_training.TRAIN_COUNT, law_training.TRAIN_SEED)
    held_out = law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, law_training.EVAL_COUNT, law_training.EVAL_SEED)
    validation = set(
        np.random.default_rng(law_training.SEED)
        .choice(len(training), int(law_training.SFT_TEST_SHARE * len(training)), replace=False)
        .tolist()
    )
    for task in training + held_out:
        if Counter(task["data"].split) != {"train": 144, "valid": 48, "test": 48}:
            raise ValueError(f"Unexpected frozen row split for {task['id']}")
    output.mkdir(parents=True)
    entries = [
        _export_task(output, task, f"train-{i:03d}", "validation" if i in validation else "train")
        for i, task in enumerate(training)
    ]
    entries.extend(_export_task(output, task, f"heldout-{i:03d}", "held_out") for i, task in enumerate(held_out))
    entries.extend(
        _export_task(output, task, f"calibration-{i:03d}", "calibration") for i, task in enumerate(_calibration_tasks())
    )
    manifest = {
        "schema": DATASET_SCHEMA,
        "source": {
            "module": "competition.forecast_pilot.law_tasks",
            "training_seed": law_training.TRAIN_SEED,
            "held_out_seed": law_training.EVAL_SEED,
            "task_partition_seed": law_training.SEED,
        },
        "task_counts": dict(Counter(entry["task_partition"] for entry in entries)),
        "tasks": entries,
    }
    _write_json(output / "manifest.json", manifest)
    families = sorted({entry["family"] for entry in entries} - {"calibration"})
    selected = [min((entry for entry in entries if entry["family"] == family), key=lambda e: e["id"]) for family in families]
    selected.extend(entry for entry in entries if entry["task_partition"] == "calibration")
    _write_json(
        output / "baseline_tasks.json",
        {
            "schema": BASELINE_SCHEMA,
            "selection": "Smallest frozen task ID in each of nine law families, plus all three calibration tasks.",
            "dataset_manifest_sha256": _digest(output / "manifest.json"),
            "tasks": selected,
        },
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = export_dataset(args.output)
    logger.info("Exported %d tasks to %s: %s", len(manifest["tasks"]), args.output, manifest["task_counts"])


if __name__ == "__main__":
    main()
