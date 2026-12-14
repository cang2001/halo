"""Prepare anonymous numerical matrices from immutable exported regression tasks."""

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCHEMA = "matrix-symbolic-regression-v1"
TASK_SCHEMA = "symbolic-regression-task-v1"
SOURCE_SCHEMA = "symbolic-regression-dataset-v1"
PARTITIONS = {"train": "train.jsonl", "validation": "validation.jsonl", "held_out": "test.jsonl"}
ARRAY_FILES = ("X.npy", "y.npy", "row_split.npy")
TASK_FILES = (*ARRAY_FILES, "task.json")
ROW_COUNTS = {"train": 144, "valid": 48, "test": 48}
METADATA_FIELDS = {"schema", "id", "slug", "task_partition", "feature_aliases", "feature_scales", "y_scale"}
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
    "Other listed functions have their usual meanings. Prefer a compact expression supported by the data. "
    "Fitted coefficients are bounded to [-100,100]. The user message is a numerical matrix in CSV format: "
    "x0, x1, ... are input columns and the last column y is the target. Every fitting row is included. "
    "Columns use fitting-only maximum-absolute-value normalization, without centering. "
    "Displayed values have six significant digits; coefficient fitting uses full-precision fitting values."
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_messages(task: dict) -> list[dict]:
    """Expose only all 144 fitting rows, anonymous aliases, and generic DSL instructions."""
    x, y, split = np.asarray(task["X"]), np.asarray(task["y"]), np.asarray(task["split"])
    if x.ndim != 2 or y.shape != (len(x),) or split.shape != y.shape:
        raise ValueError("Incompatible matrix shapes")
    fitting = split == "train"
    if int(fitting.sum()) != ROW_COUNTS["train"]:
        raise ValueError("The matrix prompt must contain every one of the 144 fitting rows")
    if not np.isfinite(x[fitting]).all() or not np.isfinite(y[fitting]).all():
        raise ValueError("Fitting matrix values must be finite")
    aliases = [f"x{i}" for i in range(x.shape[1])]
    lines = [",".join([*aliases, "y"])]
    lines.extend(
        ",".join(format(float(value), ".6g") for value in [*row, target])
        for row, target in zip(x[fitting], y[fitting], strict=True)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def _safe_directory(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Task path must remain inside its dataset")
    return path


def _verify_files(directory: Path, hashes: dict) -> None:
    for name in TASK_FILES:
        if name not in hashes or file_sha256(directory / name) != hashes[name]:
            raise ValueError(f"Task artifact hash mismatch: {directory / name}")


def load_manifest(root: Path) -> dict:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported matrix dataset schema")
    identifiers = [entry["id"] for entry in manifest["tasks"]]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate task IDs in matrix manifest")
    if any(entry["task_partition"] not in PARTITIONS for entry in manifest["tasks"]):
        raise ValueError("Unknown matrix task partition")
    return manifest


def _load_numeric_task(directory: Path) -> dict:
    """Read the legacy numeric format without importing semantic dataset generators."""
    metadata = json.loads((directory / "task.json").read_text())
    if metadata["schema"] != TASK_SCHEMA:
        raise ValueError("Unsupported numeric task schema")
    x, y, split = (np.load(directory / name, allow_pickle=False) for name in ARRAY_FILES)
    scales = np.asarray(metadata["feature_scales"], dtype=np.float64)
    y_scale = metadata["y_scale"]
    if x.ndim != 2 or y.shape != (len(x),) or split.shape != y.shape or scales.shape != (x.shape[1],):
        raise ValueError("Task arrays or normalization factors have incompatible shapes")
    if metadata["feature_aliases"] != [f"x{i}" for i in range(x.shape[1])]:
        raise ValueError("Task aliases must match its anonymous numeric columns")
    if not np.isfinite(scales).all() or (scales <= 0).any() or not np.isfinite(y_scale) or y_scale <= 0:
        raise ValueError("Task normalization factors must be finite and positive")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Task arrays must be finite")
    task = {"metadata": metadata, "X": x / scales, "y": y / y_scale, "split": split}
    if Counter(task["split"]) != ROW_COUNTS:
        raise ValueError("Expected 144 fitting, 48 reward/validation, and 48 test rows")
    return task


def load_matrix_task(root: Path, task_id: str, *, manifest: dict | None = None) -> dict:
    root = Path(root)
    manifest = load_manifest(root) if manifest is None else manifest
    entries = [entry for entry in manifest["tasks"] if entry["id"] == task_id]
    if len(entries) != 1:
        raise ValueError(f"Unknown matrix task ID: {task_id}")
    entry = entries[0]
    directory = _safe_directory(root, entry["path"])
    _verify_files(directory, entry["hashes"])
    task = _load_numeric_task(directory)
    metadata = task["metadata"]
    if set(metadata) != METADATA_FIELDS or metadata["id"] != task_id or metadata["slug"] != task_id:
        raise ValueError("Matrix task metadata must contain only its anonymous numeric contract")
    if metadata["task_partition"] != entry["task_partition"]:
        raise ValueError("Task partition differs from the frozen manifest")
    return task


def load_rows(root: Path, name: str) -> list[dict]:
    """Read a prepared split and verify both its bytes and every anonymous prompt."""
    root = Path(root)
    manifest = load_manifest(root)
    record = manifest["splits"][name]
    path = root / record["file"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError("Prepared JSONL hash mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != record["rows"] or len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Prepared split has missing or duplicate rows")
    for row in rows:
        task = load_matrix_task(root, row["task_id"], manifest=manifest)
        entry = next(item for item in manifest["tasks"] if item["id"] == row["task_id"])
        if row["task_path"] != entry["path"]:
            raise ValueError("Prepared row path differs from its frozen task")
        if row["id"] != row["task_id"] or row["task_partition"] != task["metadata"]["task_partition"]:
            raise ValueError("Prepared row identity differs from its task")
        if row["prompt"] != build_messages(task):
            raise ValueError("Prepared prompt differs from the anonymous fitting matrix")
        if name in PARTITIONS and row["task_partition"] != name:
            raise ValueError("Task appears in the wrong prepared partition")
    return rows


def prepare(source: Path, output: Path) -> dict:
    """Copy only numerical artifacts; never read oracle files or legacy semantic prompts."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    original = json.loads((source / "manifest.json").read_text())
    if original.get("schema") != SOURCE_SCHEMA:
        raise ValueError("Expected the frozen symbolic-regression dataset")
    entries = [entry for entry in original["tasks"] if entry["task_partition"] != "calibration"]
    if any(entry["task_partition"] not in PARTITIONS for entry in entries):
        raise ValueError("Unknown source task partition")
    train_families = {entry["family"] for entry in entries if entry["task_partition"] != "held_out"}
    heldout_families = {entry["family"] for entry in entries if entry["task_partition"] == "held_out"}
    if train_families & heldout_families:
        raise ValueError("Held-out families overlap training or task validation")
    output.mkdir(parents=True)
    (output / "tasks").mkdir()
    tasks, rows, audit = [], [], {}
    for index, entry in enumerate(entries):
        directory = _safe_directory(source, entry["path"])
        _verify_files(directory, entry["hashes"])
        task = _load_numeric_task(directory)
        if task["metadata"]["task_partition"] != entry["task_partition"]:
            raise ValueError("Source task partition differs from its manifest")
        if Counter(task["split"]) != ROW_COUNTS:
            raise ValueError("Every matrix task must preserve the original 144/48/48 rows")
        raw_x, raw_y = (np.load(directory / name, allow_pickle=False) for name in ("X.npy", "y.npy"))
        fit = task["split"] == "train"
        scales = np.max(np.abs(raw_x[fit]), axis=0)
        scales[scales == 0] = 1.0
        target_scale = float(np.max(np.abs(raw_y[fit]))) or 1.0
        if (
            not np.array_equal(scales, task["metadata"]["feature_scales"])
            or target_scale != task["metadata"]["y_scale"]
        ):
            raise ValueError("Source normalization is not based exclusively on fitting rows")
        task_id = f"matrix-{index:05d}"
        relative = f"tasks/{task_id}"
        target = output / relative
        target.mkdir()
        for name in ARRAY_FILES:
            shutil.copyfile(directory / name, target / name)
        metadata = {
            "schema": TASK_SCHEMA,
            "id": task_id,
            "slug": task_id,
            "task_partition": entry["task_partition"],
            "feature_aliases": [f"x{i}" for i in range(raw_x.shape[1])],
            "feature_scales": scales.tolist(),
            "y_scale": target_scale,
        }
        write_json(target / "task.json", metadata)
        tasks.append(
            {
                "id": task_id,
                "path": relative,
                "task_partition": entry["task_partition"],
                "hashes": {name: file_sha256(target / name) for name in TASK_FILES},
            }
        )
        audit[task_id] = {
            "source_path": entry["path"],
            "family": entry["family"],
            "source_hashes": {name: entry["hashes"][name] for name in TASK_FILES},
        }
        rows.append(
            {
                "id": task_id,
                "task_id": task_id,
                "task_partition": entry["task_partition"],
                "task_path": relative,
                "prompt": build_messages(task),
            }
        )
    pilot = []
    for partition in ("validation", "held_out"):
        families = sorted({audit[row["id"]]["family"] for row in rows if row["task_partition"] == partition})
        for family in families:
            candidates = [
                row for row in rows if row["task_partition"] == partition and audit[row["id"]]["family"] == family
            ]
            pilot.append(min(candidates, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest()))
    splits = {}
    for name, filename in {**PARTITIONS, "pilot_eval": "pilot_eval.jsonl"}.items():
        selected = pilot if name == "pilot_eval" else [row for row in rows if row["task_partition"] == name]
        path = output / filename
        path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in selected))
        splits[name] = {"file": filename, "rows": len(selected), "sha256": file_sha256(path)}
    write_json(output / "prompt_example.json", rows[0]["prompt"])
    (output / "prompt_example.txt").write_text("\n\n".join(message["content"] for message in rows[0]["prompt"]) + "\n")
    manifest = {
        "schema": SCHEMA,
        "source_root": str(source),
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "task_counts": dict(Counter(row["task_partition"] for row in rows)),
        "row_counts": ROW_COUNTS,
        "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "normalization": "Fitting-only maximum absolute value; no centering; prompt display uses .6g",
        "row_roles": {
            "train": "Visible fitting rows; fit c0..c5 only here",
            "valid": "Hidden reward rows only for training tasks; candidate ranking for evaluation tasks",
            "test": "Final evaluation only after candidate selection",
        },
        "pilot_selection": "One per source family from validation/held_out; minimum SHA256 of anonymous task ID",
        "pilot_task_ids": [row["id"] for row in pilot],
        "heldout_families_disjoint": True,
        "splits": splits,
        "tasks": tasks,
        "source_audit_not_for_prompts": audit,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.source, args.output)
    sys.stdout.write(
        json.dumps({"task_counts": result["task_counts"], "pilot_tasks": len(result["pilot_task_ids"])}) + "\n"
    )


if __name__ == "__main__":
    main()
