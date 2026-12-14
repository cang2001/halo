"""Freeze the ten application tasks as anonymous, fitting-only numerical matrices."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from competition.forecast_pilot.suite_data import CARDS, load_suite
from competition.forecast_pilot.suite_static import SOURCES
from competition.forecast_pilot.suite_timeseries import TIME_SOURCES
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS
from competition.symbolic_regression.matrix_tasks import SYSTEM, file_sha256, write_json

SCHEMA = "real-matrix-evaluation-v1"
TASK_SCHEMA = "real-matrix-task-v1"
TASKS = ("wine", "yacht", "building", "auto", "abalone", "power", "forest", "appliances", "traffic", "co2")
MODEL = "Qwen/Qwen3-14B"
MAX_PROMPT_TOKENS = 24576
TASK_FILES = ("X.npy", "y.npy", "row_split.npy", "groups.npy", "source_positions.npy", "source_rows.npy", "task.json")


def _source_specs() -> dict:
    return {
        name: (
            {"file": SOURCES[name].file, "url": SOURCES[name].download, "sha256": SOURCES[name].sha256}
            if name in SOURCES
            else {key: TIME_SOURCES[name][key] for key in ("file", "url", "sha256")}
        )
        for name in TASKS
    }


def _model_revision(model: str, revision: str | None) -> str:
    if model not in MODEL_REVISIONS or revision not in (None, MODEL_REVISIONS[model]):
        raise ValueError("Real-data evaluation requires a supported, pinned model revision")
    return MODEL_REVISIONS[model]


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if path == root.resolve() or not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path must remain inside the frozen evaluation")
    return path


def build_messages(task: dict) -> list[dict]:
    """Display every selected fitting row and no semantic or held-out information."""
    x, y, split = (np.asarray(task[key]) for key in ("X", "y", "split"))
    if x.ndim != 2 or y.shape != (len(x),) or split.shape != y.shape:
        raise ValueError("Incompatible numerical task shapes")
    fitting = split == "train"
    if not fitting.any() or not np.isfinite(x[fitting]).all() or not np.isfinite(y[fitting]).all():
        raise ValueError("The fitting matrix must be nonempty and finite")
    lines = [",".join([*(f"x{i}" for i in range(x.shape[1])), "y"])]
    lines.extend(
        ",".join(format(float(value), ".6g") for value in [*row, target])
        for row, target in zip(x[fitting], y[fitting], strict=True)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def audit_prompt_tokens(rows: list[dict], tokenizer, *, max_prompt_tokens: int = MAX_PROMPT_TOKENS) -> dict:
    """Count the actual thinking chat template; refuse truncation before generation."""
    counts = {}
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        # Match generation exactly; tokenize=True can return a BatchEncoding whose
        # length counts mapping keys rather than the tokens in input_ids.
        counts[row["task_id"]] = len(tokenizer.encode(rendered, add_special_tokens=False))
    if any(count > max_prompt_tokens for count in counts.values()):
        oversized = {name: count for name, count in counts.items() if count > max_prompt_tokens}
        raise ValueError(f"Real-data prompts exceed {max_prompt_tokens} tokens; truncation is forbidden: {oversized}")
    return counts


def _numeric_task(name: str, data, cap: int, seed: int) -> dict:
    x = data.features.to_numpy(dtype=np.float64)
    y = data.target.to_numpy(dtype=np.float64)
    split = np.asarray(data.split, dtype=str)
    groups = np.asarray(data.groups, dtype=str)
    source_rows = np.asarray([str(value) for value in data.features.index], dtype=str)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or split.shape != y.shape
        or groups.shape != y.shape
        or not data.features.index.equals(data.target.index)
        or len(set(source_rows)) != len(source_rows)
        or set(split) != {"train", "valid", "test"}
        or np.isinf(x).any()
        or not np.isfinite(y).all()
    ):
        raise ValueError(f"Invalid source task: {name}")
    fitting = np.flatnonzero(split == "train")
    ranked = sorted(
        fitting,
        key=lambda position: hashlib.sha256(f"{seed}:{name}:{source_rows[position]}".encode()).hexdigest(),
    )
    chosen = np.sort(ranked[:cap])
    kept = np.sort(np.concatenate([chosen, np.flatnonzero(split != "train")]))
    medians = []
    for column in x[chosen].T:
        observed = column[np.isfinite(column)]
        if not len(observed):
            raise ValueError(f"No observed fitting value for a feature in {name}")
        medians.append(float(np.median(observed)))
    raw_x = np.where(np.isnan(x[kept]), np.asarray(medians), x[kept])
    raw_y, kept_split = y[kept], split[kept]
    fit = kept_split == "train"
    scales = np.max(np.abs(raw_x[fit]), axis=0)
    scales[scales == 0] = 1.0
    y_scale = float(np.max(np.abs(raw_y[fit]))) or 1.0
    metadata = {
        "schema": TASK_SCHEMA,
        "task_partition": "held_out",
        "feature_aliases": [f"x{i}" for i in range(x.shape[1])],
        "feature_scales": scales.tolist(),
        "y_scale": y_scale,
        "imputation_medians": medians,
        "preprocessing_fit": "selected_prompt_rows_only",
        "normalization": "maximum_absolute_value_without_centering",
        "source_slug": name,
        "source_feature_names": list(data.features.columns),
        "target_transform": "log1p_area" if name == "forest" else "identity",
        "source_row_counts": dict(Counter(split)),
        "row_counts": dict(Counter(kept_split)),
        "fitting_source_positions": chosen.tolist(),
        "fitting_row_cap": cap,
    }
    return {
        "metadata": metadata,
        "X": raw_x / scales,
        "y": raw_y / y_scale,
        "y_original": raw_y,
        "split": kept_split,
        "raw_X": raw_x,
        "groups": groups[kept],
        "source_positions": kept,
        "source_rows": source_rows[kept],
    }


def _rows(tasks: list[dict]) -> list[dict]:
    return [
        {
            "id": f"real-{index:05d}",
            "task_id": f"real-{index:05d}",
            "task_partition": "held_out",
            "task_path": f"tasks/real-{index:05d}",
            "prompt": build_messages(task),
        }
        for index, task in enumerate(tasks)
    ]


def prepare(
    cache: Path,
    output: Path,
    *,
    model: str = MODEL,
    revision: str | None = None,
    max_fitting_rows: int = 144,
    tokenizer=None,
    seed: int = 20261214,
) -> dict:
    """Freeze all ten cached tasks, retaining the original validation and test partitions."""
    cache, output = Path(cache).resolve(), Path(output).resolve()
    revision = _model_revision(model, revision)
    if type(max_fitting_rows) is not int or not 8 <= max_fitting_rows <= 144 or type(seed) is not int:
        raise ValueError("Choose an integer fitting-row cap from 8 to 144 and an integer seed")
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ValueError("Frozen output and original source cache must be separate")
    sources = _source_specs()
    # Cached files are mandatory: load_suite cannot enter its download/cache-write path.
    for spec in sources.values():
        path = cache / spec["file"]
        if not path.is_file():
            raise FileNotFoundError(f"All ten pinned sources must be cached before preparation: {path}")
        if file_sha256(path) != spec["sha256"]:
            raise ValueError(f"Pinned source hash mismatch: {path}")
    data = {name: load_suite(name, cache, include_test=True) for name in TASKS}
    caps = [max_fitting_rows]
    if tokenizer is not None:
        caps += [cap for cap in (128, 112, 96, 80, 64, 48, 32, 16, 8) if cap < max_fitting_rows]
    counts = None
    attempts = []
    for cap in caps:
        tasks = [_numeric_task(name, data[name], cap, seed) for name in TASKS]
        rows = _rows(tasks)
        if tokenizer is None:
            break
        try:
            counts = audit_prompt_tokens(rows, tokenizer)
        except ValueError:
            attempts.append({"fitting_row_cap": cap, "fits": False})
            if cap == caps[-1]:
                raise
        else:
            attempts.append({"fitting_row_cap": cap, "fits": True})
            break
    output.mkdir(parents=True)
    entries = []
    for name, task, row in zip(TASKS, tasks, rows, strict=True):
        directory = output / row["task_path"]
        directory.mkdir(parents=True)
        task["metadata"]["id"] = row["task_id"]
        arrays = (task["raw_X"], task["y_original"], task["split"], task["groups"], task["source_positions"], task["source_rows"])
        for filename, values in zip(TASK_FILES[:-1], arrays, strict=True):
            np.save(directory / filename, values, allow_pickle=False)
        write_json(directory / "task.json", task["metadata"])
        entries.append(
            {
                "id": row["task_id"],
                "path": row["task_path"],
                "task_partition": "held_out",
                "source_slug": name,
                "title": CARDS[name]["title"],
                "split_policy": CARDS[name]["split"],
                "row_counts": task["metadata"]["row_counts"],
                "hashes": {filename: file_sha256(directory / filename) for filename in TASK_FILES},
            }
        )
    rows_path = output / "evaluation.jsonl"
    rows_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "schema": SCHEMA,
        "model": model,
        "revision": revision,
        "sources": sources,
        "source_loader": "competition.forecast_pilot.suite_data.load_suite(include_test=True)",
        "source_loader_sha256": {
            name: file_sha256(Path(__file__).parents[1] / "forecast_pilot" / name)
            for name in ("suite_data.py", "suite_static.py", "suite_timeseries.py", "domain_data.py", "sources.py")
        },
        "preparation_code_sha256": file_sha256(Path(__file__)),
        "tasks": entries,
        "rows": {"file": rows_path.name, "sha256": file_sha256(rows_path), "rows": len(rows)},
        "protocol": {
            "samples_per_task": 8,
            "seed": seed,
            "max_new_tokens": 8192,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_fitting_rows": max_fitting_rows,
            "fitting_row_cap": cap,
            "fitting_selection": "lowest_sha256(seed:source_slug:source_row_identity), restored_source_order",
            "coefficient_fit": "selected_prompt_rows_only",
            "candidate_selection": "validation_only",
            "validation_and_test": "all_original_suite_rows",
            "token_audit": {"counts": counts, "attempts": attempts, "required_before_generation": counts is None},
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(root: Path) -> dict:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported real-data evaluation schema")
    _model_revision(manifest.get("model"), manifest.get("revision"))
    if manifest.get("revision") != MODEL_REVISIONS[manifest["model"]] or manifest.get("sources") != _source_specs():
        raise ValueError("Frozen model or source identity differs from the pinned evaluation")
    entries = manifest.get("tasks", [])
    if [entry.get("source_slug") for entry in entries] != list(TASKS):
        raise ValueError("The real-data evaluation must contain all ten tasks in frozen order")
    if any(
        entry.get("id") != f"real-{index:05d}" or entry.get("task_partition") != "held_out"
        for index, entry in enumerate(entries)
    ):
        raise ValueError("Invalid real-data task identity or partition")
    protocol = manifest["protocol"]
    if not 8 <= protocol["fitting_row_cap"] <= protocol["max_fitting_rows"] <= 144:
        raise ValueError("Invalid frozen fitting-row cap")
    return manifest


def load_task(root: Path, task_id: str, *, manifest: dict | None = None) -> dict:
    """Verify frozen arrays and return the complete-expression scorer's numerical contract."""
    root = Path(root)
    manifest = load_manifest(root) if manifest is None else manifest
    entries = [entry for entry in manifest["tasks"] if entry["id"] == task_id]
    if len(entries) != 1:
        raise ValueError(f"Unknown real-data task ID: {task_id}")
    entry = entries[0]
    directory = _safe_path(root, entry["path"])
    if set(entry["hashes"]) != set(TASK_FILES):
        raise ValueError("Incomplete frozen task hashes")
    for name in TASK_FILES:
        if file_sha256(directory / name) != entry["hashes"][name]:
            raise ValueError(f"Real-data task artifact hash mismatch: {name}")
    x, y, split, groups, positions, source_rows = (
        np.load(directory / name, allow_pickle=False) for name in TASK_FILES[:-1]
    )
    metadata = json.loads((directory / "task.json").read_text())
    if (
        metadata["schema"] != TASK_SCHEMA
        or metadata["id"] != task_id
        or metadata["source_slug"] != entry["source_slug"]
        or metadata["task_partition"] != "held_out"
        or metadata["fitting_row_cap"] != manifest["protocol"]["fitting_row_cap"]
        or x.ndim != 2
        or any(values.shape != (len(x),) for values in (y, split, groups, positions, source_rows))
        or set(split) != {"train", "valid", "test"}
        or metadata["feature_aliases"] != [f"x{i}" for i in range(x.shape[1])]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.all(np.diff(positions) > 0)
        or len(set(source_rows)) != len(source_rows)
    ):
        raise ValueError("Invalid frozen real-data task contract")
    counts = dict(Counter(split))
    source_counts = metadata["source_row_counts"]
    if (
        counts != metadata["row_counts"]
        or counts != entry["row_counts"]
        or counts["train"] != min(source_counts["train"], metadata["fitting_row_cap"])
        or any(counts[part] != source_counts[part] for part in ("valid", "test"))
        or positions[split == "train"].tolist() != metadata["fitting_source_positions"]
    ):
        raise ValueError("Frozen task must retain every validation/test row and exactly the selected fitting rows")
    fitting = split == "train"
    scales = np.max(np.abs(x[fitting]), axis=0)
    scales[scales == 0] = 1.0
    y_scale = float(np.max(np.abs(y[fitting]))) or 1.0
    if not np.array_equal(scales, metadata["feature_scales"]) or y_scale != metadata["y_scale"]:
        raise ValueError("Normalization must use only the selected fitting rows")
    return {
        "metadata": metadata,
        "X": x / scales,
        "y": y / y_scale,
        "y_original": y,
        "split": split,
        "groups": groups,
        "source_positions": positions,
        "source_rows": source_rows,
    }


def load_rows(root: Path) -> list[dict]:
    root = Path(root)
    manifest = load_manifest(root)
    record = manifest["rows"]
    path = _safe_path(root, record["file"])
    if file_sha256(path) != record["sha256"]:
        raise ValueError("Prepared real-data JSONL hash mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != record["rows"] or [row["task_id"] for row in rows] != [e["id"] for e in manifest["tasks"]]:
        raise ValueError("Prepared real-data rows differ from the ten frozen tasks")
    for row, entry in zip(rows, manifest["tasks"], strict=True):
        task = load_task(root, row["task_id"], manifest=manifest)
        if (
            row["id"] != entry["id"]
            or row["task_path"] != entry["path"]
            or row["task_partition"] != "held_out"
            or row["prompt"] != build_messages(task)
        ):
            raise ValueError("Prepared prompt differs from its anonymous fitting matrix")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL, choices=MODEL_REVISIONS)
    parser.add_argument("--revision")
    parser.add_argument("--max-fitting-rows", type=int, default=144)
    args = parser.parse_args()
    prepare(args.cache, args.output, model=args.model, revision=args.revision, max_fitting_rows=args.max_fitting_rows)


if __name__ == "__main__":
    main()
