"""Evaluate complete formulas on frozen application datasets with validation-only selection."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from competition.symbolic_regression import equations, matrix_evaluate, matrix_reward, real_data_protocol
from competition.symbolic_regression.generate_thinking_vllm import atomic_json, file_sha256
from competition.symbolic_regression.matrix_rollout import validate_model_revision

SCHEMA = "real-formula-evaluation-v1"
CELLS = {
    "original": "Original",
    "cookbook_sft": "Number Cookbook SFT",
    "sft_grpo": "Number Cookbook SFT + GRPO",
    "grpo_only": "GRPO only",
}
METRICS = ("mse", "rmse", "mae", "nmse", "r2", "coverage_1pct")
METHOD = {
    "prediction": "One complete scalar formula; c0..c5 fitted on the visible fitting rows only",
    "selection": "Maximum validation reward among valid formulas; ties choose lowest sample index",
    "validation_reward": "max(0,1/(1+validation_NMSE)-0.001*AST_nodes); invalid formula reward is zero",
    "test": "Every frozen test row; no refitting or candidate reselection after viewing test values",
    "mse_rmse_mae": "Original suite-target units after undoing scale; declared source target transforms are retained",
    "nmse": "Test MSE divided by fitting-target variance; normalized variance floor is 1e-12",
    "r2": "1 - test squared-error sum / test target centered sum of squares; null for constant targets",
    "coverage_1pct": "abs(error)<=0.01*max(abs(y),0.001*RMS(y_fit),1e-12), in original target units",
    "failure": "Missing, invalid or numerically failing test metrics remain null and retain their counts",
    "baseline": "Constant predictor equal to the mean of visible fitting targets",
    "aggregation": "Tasks have equal weight for aggregate NMSE/R2; no pooling of errors across target units",
}


def verify_response(manifest: dict, tasks: list[dict], response: dict, cell: str) -> list[dict]:
    if cell not in CELLS:
        raise ValueError("Unknown real-data evaluation cell")
    validate_model_revision(response.get("model"), response.get("revision"))
    if (response["model"], response["revision"]) != (manifest["model"], manifest["revision"]):
        raise ValueError("Response model revision differs from the frozen real-data protocol")
    if response.get("round") != f"real-{cell}":
        raise ValueError("Response phase differs from the requested model cell")
    if type(response.get("policy_step")) is not int or response["policy_step"] < 0:
        raise ValueError("Response must identify its nonnegative policy step")
    if cell == "original":
        if response.get("adapter_path") is not None or response.get("adapter_files_sha256") != {}:
            raise ValueError("Original-model evaluation cannot contain an adapter")
    elif not isinstance(response.get("adapter_path"), str) or not response["adapter_path"] or not isinstance(
        response.get("adapter_files_sha256"), dict
    ) or not response["adapter_files_sha256"]:
        raise ValueError("Trained-model evaluation requires its adapter path and file hashes")
    protocol = manifest["protocol"]
    if protocol["samples_per_task"] != 8:
        raise ValueError("Real-data evaluation requires eight candidates per task")
    rows = matrix_evaluate._verify_response(response, tasks)
    for index, row in enumerate(rows):
        if row.get("seed") != protocol["seed"] + index // 8:
            raise ValueError("Response differs from the frozen matched generation seeds")
    return rows


def original_scale_metrics(predictions, task: dict, split: str = "test") -> dict:
    """Score every requested row; retain undefined R2 rather than forcing a finite value."""
    partitions = np.asarray(task["split"])
    target = np.asarray(task["y_original"], dtype=float)[partitions == split]
    fit_target = np.asarray(task["y_original"], dtype=float)[partitions == "train"]
    prediction = np.asarray(predictions, dtype=float)
    scale = float(task["metadata"]["y_scale"])
    if prediction.shape != target.shape or target.ndim != 1 or not len(target) or not len(fit_target):
        raise ValueError("Metrics require predictions for every frozen scoring row")
    if not math.isfinite(scale) or scale <= 0 or not all(
        np.isfinite(values).all() for values in (prediction, target, fit_target)
    ):
        raise ValueError("Metrics require finite targets, predictions, and a positive fitting scale")
    with np.errstate(over="ignore", invalid="ignore"):
        error = prediction - target
        mse, mae = float(np.mean(np.square(error))), float(np.mean(np.abs(error)))
        fitting_variance = float(np.var(np.asarray(task["y"])[partitions == "train"]))
        denominator = max(fitting_variance, equations.VARIANCE_FLOOR) * scale**2
        centered_sum = float(np.square(target - np.mean(target)).sum())
        squared_error_sum = float(np.square(error).sum())
    if not all(math.isfinite(value) for value in (mse, mae, denominator, centered_sum, squared_error_sum)):
        raise ValueError("Equation produced nonfinite test metrics")
    nmse = mse / denominator
    r2 = 1 - squared_error_sum / centered_sum if centered_sum > 0 else None
    if not math.isfinite(nmse) or (r2 is not None and not math.isfinite(r2)):
        raise ValueError("Equation produced nonfinite normalized test metrics")
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
        "nmse": nmse,
        "r2": r2,
        "r2_undefined_reason": "constant_test_targets" if r2 is None else None,
        "nmse_denominator": denominator,
        "target_scale": scale,
        **matrix_reward.coverage_metrics(prediction, target, fit_target),
    }


def aggregate_tasks(tasks: list[dict]) -> dict:
    selected = [task["selected_test"] for task in tasks]
    finite = [metrics for metrics in selected if metrics is not None]
    candidates = [candidate for task in tasks for candidate in task["candidates"]]
    return {
        "tasks": len(tasks),
        "selected_tasks_with_test_metrics": len(finite),
        "tasks_without_selected_formula": sum(task["selected_sample"] is None for task in tasks),
        "selected_test_failures": sum(
            task["selected_sample"] is not None and task["selected_test"] is None for task in tasks
        ),
        "candidates": len(candidates),
        "valid_candidates": sum(candidate["score"]["valid"] for candidate in candidates),
        "candidates_with_test_metrics": sum(candidate["test"] is not None for candidate in candidates),
        "mean_selected_nmse": float(np.mean([row["nmse"] for row in finite]))
        if len(finite) == len(tasks) and finite else None,
        "mean_selected_r2": float(np.mean([row["r2"] for row in finite]))
        if len(finite) == len(tasks) and finite and all(row["r2"] is not None for row in finite) else None,
        "finite_selected_mean_nmse": float(np.mean([row["nmse"] for row in finite])) if finite else None,
        "finite_selected_task_count": len(finite),
        "status_counts": dict(Counter(candidate["test_status"] for candidate in candidates)),
    }


def evaluate_response(dataset_root: Path, response: dict, output: Path, cell: str) -> dict:
    """Commit validation choices before scoring all held-out application rows."""
    dataset_root, output = Path(dataset_root), Path(output)
    manifest = real_data_protocol.load_manifest(dataset_root)
    rows = real_data_protocol.load_rows(dataset_root)
    completions = verify_response(manifest, rows, response, cell)
    if (output / "selections.json").exists() or (output / "summary.json").exists():
        raise FileExistsError("Real-data evaluation already contains committed results")
    entries = {entry["id"]: entry for entry in manifest["tasks"]}
    tasks, loaded = [], {}
    for index, row in enumerate(rows):
        task = real_data_protocol.load_task(dataset_root, row["id"], manifest=manifest)
        loaded[row["id"]] = task
        partitions = np.asarray(task["split"])
        selection_mask = partitions != "test"
        fitting_task = {
            "X": np.asarray(task["X"])[selection_mask],
            "y": np.asarray(task["y"])[selection_mask],
            "split": partitions[selection_mask],
            "metadata": task["metadata"],
        }
        candidates = []
        for completion in completions[index * 8 : (index + 1) * 8]:
            if completion["finish_reason"] != "eos" or not completion["thinking_closed"]:
                score = matrix_reward.invalid_result("held_out", "invalid_framing", "Closed thinking and EOS required")
            else:
                score = matrix_reward.score_candidate(
                    completion["final_answer"], fitting_task, "held_out", for_training=False
                )
            if not score["valid"]:
                score["coverage_1pct"] = None
            candidates.append({
                "sample": completion["sample"],
                "finish_reason": completion["finish_reason"],
                "thinking_closed": completion["thinking_closed"],
                "score": score,
            })
        valid = [candidate for candidate in candidates if candidate["score"]["valid"]]
        selected = (
            max(valid, key=lambda candidate: (candidate["score"]["reward"], -candidate["sample"])) if valid else None
        )
        tasks.append({
            "task_id": row["id"],
            "source_task": entries[row["id"]]["source_slug"],
            "target_transform": task["metadata"].get("target_transform", "identity"),
            "task_provenance": entries[row["id"]],
            "normalization": task["metadata"],
            "n_fitting": int(np.sum(partitions == "train")),
            "n_validation": int(np.sum(partitions == "valid")),
            "n_test": int(np.sum(partitions == "test")),
            "selected_sample": selected["sample"] if selected else None,
            "selected_expression": selected["score"]["expression"] if selected else None,
            "candidates": candidates,
        })
    provenance = {
        "cell": cell,
        "model": response["model"],
        "revision": response["revision"],
        "policy_step": response["policy_step"],
        "adapter_path": response["adapter_path"],
        "adapter_files_sha256": response["adapter_files_sha256"],
        "dataset_manifest_sha256": file_sha256(dataset_root / "manifest.json"),
        "frozen_rows_sha256": matrix_evaluate._sha(rows),
        "response_sha256": matrix_evaluate._sha(response),
        "seed": manifest["protocol"]["seed"],
        "samples_per_task": 8,
        "generation_protocol": manifest["protocol"],
        "sources": manifest.get("sources"),
        "preparation_code_sha256": manifest.get("preparation_code_sha256"),
        "source_loader_sha256": manifest.get("source_loader_sha256"),
        "scoring_source_sha256": {
            path.name: file_sha256(path)
            for path in (Path(__file__), Path(equations.__file__), Path(matrix_reward.__file__))
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "selections.json", {"schema": SCHEMA, "provenance": provenance, "tasks": tasks})
    predictions_root = output / "predictions"
    predictions_root.mkdir()
    for record in tasks:
        identifier = record["task_id"]
        if not isinstance(identifier, str) or Path(identifier).name != identifier:
            raise ValueError("Task ID is not a safe prediction archive name")
        task = loaded[identifier]
        partitions = np.asarray(task["split"])
        targets = np.asarray(task["y_original"])[partitions == "test"]
        fitting_targets = np.asarray(task["y_original"])[partitions == "train"]
        baseline = np.full(len(targets), np.mean(fitting_targets))
        record["fitting_mean_baseline"] = original_scale_metrics(baseline, task)
        arrays = {
            "target": targets,
            "fitting_mean_baseline": baseline,
            "row_positions": np.flatnonzero(partitions == "test"),
            **{name: np.asarray(task[name])[partitions == "test"]
               for name in ("source_positions", "source_rows", "groups")},
        }
        for candidate in record["candidates"]:
            candidate.update(test=None, test_status="invalid_candidate")
            fit = candidate["score"]["fit"]
            if fit is None:
                continue
            try:
                normalized = equations.evaluate_expression(fit, task, split="test")
                predictions = np.asarray(normalized["predictions"]) * float(task["metadata"]["y_scale"])
                candidate["test"] = original_scale_metrics(predictions, task)
                candidate["test_status"] = "evaluated"
                arrays[f"candidate_{candidate['sample']}"] = predictions
            except (ValueError, FloatingPointError, OverflowError) as error:
                candidate.update(test_status="test_numerical_failure", test_error=str(error))
        chosen = record["selected_sample"]
        record["selected_test"] = record["candidates"][chosen]["test"] if chosen is not None else None
        record["valid_candidates"] = sum(candidate["score"]["valid"] for candidate in record["candidates"])
        finite = [candidate["test"] for candidate in record["candidates"] if candidate["test"] is not None]
        record["candidates_with_test_metrics"] = len(finite)
        record["all8_mean_test"] = {
            metric: float(np.mean([values[metric] for values in finite]))
            if len(finite) == 8 and all(values[metric] is not None for values in finite) else None
            for metric in METRICS
        }
        record["finite_candidate_mean_test"] = {
            metric: float(np.mean([values[metric] for values in finite]))
            if finite and all(values[metric] is not None for values in finite) else None
            for metric in METRICS
        }
        archive = predictions_root / f"{identifier}.npz"
        np.savez_compressed(archive, **arrays)
        record["predictions_file"] = archive.relative_to(output).as_posix()
        record["predictions_sha256"] = file_sha256(archive)
    summary = {
        "schema": SCHEMA,
        "provenance": provenance,
        "method": METHOD,
        "selections_sha256": file_sha256(output / "selections.json"),
        "all_tasks": aggregate_tasks(tasks),
        "tasks": tasks,
    }
    atomic_json(output / "summary.json", summary)
    return summary


def combine_reports(summary_paths: list[Path], output: Path) -> dict:
    """Compare only matched task/model protocols; report missing outcomes without imputation."""
    if not summary_paths:
        raise ValueError("At least one completed real-data summary is required")
    summaries = [json.loads(Path(path).read_text()) for path in summary_paths]
    first = summaries[0]
    fields = ("model", "revision", "dataset_manifest_sha256", "frozen_rows_sha256", "seed", "samples_per_task")
    cells = []
    for summary in summaries:
        if summary.get("schema") != SCHEMA or summary.get("method") != METHOD:
            raise ValueError("Cannot combine summaries from different evaluation methods")
        if any(summary["provenance"].get(key) != first["provenance"].get(key) for key in fields):
            raise ValueError("Cannot combine unmatched real-data protocols or models")
        if [task["task_id"] for task in summary["tasks"]] != [task["task_id"] for task in first["tasks"]]:
            raise ValueError("Cannot combine different task panels")
        cell = summary["provenance"]["cell"]
        if cell not in CELLS or cell in cells:
            raise ValueError("Combined report contains an unknown or duplicate cell")
        cells.append(cell)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for summary in summaries:
        cell = summary["provenance"]["cell"]
        for task in summary["tasks"]:
            metrics = task["selected_test"] or {}
            table.append({
                "task": task["source_task"], "task_id": task["task_id"], "cell": cell,
                "model": summary["provenance"]["model"], "n_test": task["n_test"],
                "target_transform": task["target_transform"],
                "selected_sample": task["selected_sample"], "expression": task["selected_expression"],
                "valid_candidates": task["valid_candidates"],
                "candidates_with_test_metrics": task["candidates_with_test_metrics"],
                **{metric: metrics.get(metric) for metric in METRICS},
                "mean_baseline_mse": task["fitting_mean_baseline"]["mse"],
                "mean_baseline_nmse": task["fitting_mean_baseline"]["nmse"],
            })
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = [
        f"Real/application complete-formula regression: {first['provenance']['model']}",
        "Eight formulas per task; coefficients fit only visible fitting rows; validation selects one formula.",
        "MSE/RMSE use original target units from the suite; declared source target transforms are retained.",
        "NMSE uses fitting variance; R2 uses test variance. Forest targets remain log1p(area).",
        "All frozen test rows are scored. Missing metrics are unavailable, never zero.",
        "", "task | model condition | test rows | valid/8 | MSE | RMSE | NMSE | R2",
    ]
    for row in table:
        values = ["missing" if row[key] is None else f"{row[key]:.6g}" for key in ("mse", "rmse", "nmse", "r2")]
        lines.append(
            f"{row['task']} | {CELLS[row['cell']]} | {row['n_test']} | {row['valid_candidates']}/8 | "
            + " | ".join(values)
        )
    lines.extend(["", "Reference: fitting-target-mean predictor per task"])
    for task in first["tasks"]:
        baseline = task["fitting_mean_baseline"]
        lines.append(f"{task['source_task']}: MSE={baseline['mse']:.6g}; NMSE={baseline['nmse']:.6g}")
    (output / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    combined = {
        "schema": SCHEMA, "method": METHOD,
        "source_summaries": {str(Path(path)): file_sha256(Path(path)) for path in summary_paths},
        "cells": {summary["provenance"]["cell"]: summary for summary in summaries},
        "rows": table,
    }
    atomic_json(output / "comparison.json", combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--dataset-root", type=Path, required=True)
    evaluate.add_argument("--response", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--cell", choices=CELLS, required=True)
    combine = commands.add_parser("combine")
    combine.add_argument("--summaries", type=Path, nargs="+", required=True)
    combine.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate_response(args.dataset_root, json.loads(args.response.read_text()), args.output, args.cell)
    else:
        combine_reports(args.summaries, args.output)


if __name__ == "__main__":
    main()
