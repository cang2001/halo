"""Freeze numerical prompts and score complete equations with validation-only selection."""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from competition.symbolic_regression.dataset import build_messages, load_task
from competition.symbolic_regression.equations import evaluate_expression, fit_expression, parse_completion

logger = logging.getLogger(__name__)


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _verify_artifacts(dataset: Path, entry: dict) -> None:
    for name, expected in entry["hashes"].items():
        if hashlib.sha256((dataset / entry["path"] / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dataset artifact changed: {entry['slug']}/{name}")


def prepare(dataset: Path, output: Path, revision: str, samples: int) -> dict:
    """Freeze prompts for the preselected tasks, verifying exported file hashes first."""
    if output.exists():
        raise FileExistsError(output)
    selection = json.loads((dataset / "baseline_tasks.json").read_text())
    manifest_hash = hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest()
    if manifest_hash != selection["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the frozen baseline selection")
    tasks = []
    for entry in selection["tasks"]:
        directory = dataset / entry["path"]
        _verify_artifacts(dataset, entry)
        task = load_task(directory)
        tasks.append({key: entry[key] for key in ("slug", "id", "family", "task_partition", "path")}
                     | {"messages": build_messages(task)})
    result = {
        "model": "Qwen/Qwen3-14B", "revision": revision, "samples_per_task": samples,
        "dataset_manifest_sha256": manifest_hash, "selection": selection["selection"],
        "selection_rule": "Largest validation reward, then smallest expression, then earliest sample; no refit on validation.",
        "tasks": tasks,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, result)
    return result


def _fit_candidates(task: dict, rows: list[dict]) -> tuple[list[dict], dict | None]:
    candidates = []
    for row in sorted(rows, key=lambda item: item["sample"]):
        try:
            expression = parse_completion(row["completion"])
            fitted = fit_expression(expression, task)
        except ValueError as exc:
            fitted = {"valid": False, "reward": 0.0, "error": str(exc), "structural_key": None}
        candidates.append({"sample": row["sample"], "completion": row["completion"], "fit": fitted})
    valid = [candidate for candidate in candidates if candidate["fit"]["valid"]]
    selected = min(valid, key=lambda candidate: (
        -candidate["fit"]["reward"], candidate["fit"]["complexity"], candidate["sample"]
    )) if valid else None
    return candidates, selected


def _classical_baselines(task: dict) -> dict:
    train, test = task["split"] == "train", task["split"] == "test"
    x, y = task["X"], task["y"]
    variance = max(float(np.var(y[train])), 1e-12)
    design = np.column_stack([np.ones(len(x)), x])
    coefficients, _, _, _ = np.linalg.lstsq(design[train], y[train], rcond=1e-10)
    predictions = {"training_mean": np.full(test.sum(), y[train].mean()), "linear_regression": design[test] @ coefficients}
    return {name: {"nmse": float(np.mean((prediction - y[test]) ** 2) / variance)}
            for name, prediction in predictions.items()}


def score(dataset: Path, requests: Path, generations: Path, output: Path) -> dict:
    """Select on validation, persist that selection, then score selected formulas on untouched test rows."""
    if output.exists():
        raise FileExistsError(output)
    frozen = json.loads(requests.read_text())
    generated = json.loads(generations.read_text())
    if hashlib.sha256(requests.read_bytes()).hexdigest() != generated["request_sha256"]:
        raise ValueError("Generations do not match the frozen requests")
    if generated["revision"] != frozen["revision"] or generated["model"] != frozen["model"]:
        raise ValueError("Generations use a different model revision")
    if generated["samples_per_task"] != frozen["samples_per_task"]:
        raise ValueError("Generation sample count differs from the frozen protocol")
    if hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest() != frozen["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the frozen requests")
    manifest = json.loads((dataset / "manifest.json").read_text())
    entries = {entry["slug"]: entry for entry in manifest["tasks"]}
    for entry in frozen["tasks"]:
        _verify_artifacts(dataset, entries[entry["slug"]])
    rows = generated["rows"]
    expected = {(task["slug"], index) for task in frozen["tasks"] for index in range(frozen["samples_per_task"])}
    counts = Counter((row["slug"], row["sample"]) for row in rows)
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        raise ValueError("Missing, extra, or duplicate generated replies")
    task_ids = {task["slug"]: task["id"] for task in frozen["tasks"]}
    if any(row["id"] != task_ids[row["slug"]] for row in rows):
        raise ValueError("Generated reply task id differs from the frozen requests")
    output.mkdir(parents=True)
    selections, tasks = {}, {}
    for entry in frozen["tasks"]:
        slug = entry["slug"]
        task = load_task(dataset / entry["path"])
        tasks[slug] = task
        candidates, selected = _fit_candidates(task, [row for row in rows if row["slug"] == slug])
        selections[slug] = {
            "id": entry["id"], "family": entry["family"], "task_partition": entry["task_partition"],
            "candidates": candidates, "selected": selected,
            "unique_valid_structures": len({candidate["fit"]["structural_key"] for candidate in candidates
                                            if candidate["fit"]["valid"]}),
        }
    _write(output / "selection.json", selections)
    results = {}
    for slug, selection in selections.items():
        selected = selection["selected"]
        result = {key: selection[key] for key in ("id", "family", "task_partition", "unique_valid_structures")}
        result["valid_replies"] = sum(candidate["fit"]["valid"] for candidate in selection["candidates"])
        result["baselines"] = _classical_baselines(tasks[slug])
        if selected is None:
            result.update(status="no_valid_equation", selected=None, test=None)
        else:
            result.update(status="scored", selected=selected["fit"], selected_sample=selected["sample"],
                          test=evaluate_expression(selected["fit"], tasks[slug], "test"))
        results[slug] = result
    report = {
        "model": generated["model"], "revision": generated["revision"],
        "method": "Untuned model; constants fitted on training rows, validation selection of sampled equations.",
        "samples_per_task": frozen["samples_per_task"],
        "tasks": results,
    }
    _write(output / "scorecard.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--generations", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.stage == "prepare":
        if not args.revision or args.samples < 1:
            parser.error("prepare requires --revision and a positive sample count")
        result = prepare(args.dataset, args.output, args.revision, args.samples)
    else:
        if args.requests is None or args.generations is None:
            parser.error("score requires --requests and --generations")
        result = score(args.dataset, args.requests, args.generations, args.output)
    logger.info("Completed %s for %d tasks: %s", args.stage, len(result["tasks"]), args.output)


if __name__ == "__main__":
    main()
