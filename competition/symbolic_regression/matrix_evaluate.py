"""Evaluate frozen matrix rollouts after committing validation-only candidate selections."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from competition.symbolic_regression import matrix_reward, matrix_tasks

SAMPLES = 8


def _sha(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _verify_response(response: dict, tasks: list[dict]) -> list[dict]:
    rows = response["rows"]
    expected = [(task["id"], sample) for task in tasks for sample in range(SAMPLES)]
    actual = [(row["id"], row["sample"]) for row in rows]
    if actual != expected:
        raise ValueError("Rollout rows must cover the frozen pilot in task order, with exactly samples 0..7")
    rendered = response.get("rendered_prompts", [])
    if len(rendered) != len(tasks):
        raise ValueError("Rollout must include every rendered prompt's provenance")
    for task, prompt in zip(tasks, rendered, strict=True):
        if prompt["id"] != task["id"] or prompt["messages_sha256"] != _sha(task["prompt"]):
            raise ValueError("Rollout prompt differs from the frozen matrix-only prompt")
    for row in rows:
        if row.get("task_id", row["id"]) != row["id"]:
            raise ValueError("Completion task ID differs from its rollout ID")
        if type(row.get("thinking_closed")) is not bool or row.get("finish_reason") not in {"eos", "length"}:
            raise ValueError("Completion is missing actual thinking/EOS framing metadata")
        if not isinstance(row.get("final_answer"), str):
            raise ValueError("Completion final answer must be text")
    return rows


def _aggregate(tasks: list[dict]) -> dict:
    candidates = [candidate for task in tasks for candidate in task["candidates"]]
    finite_nmse = [candidate["test"]["nmse"] for candidate in candidates if candidate["test"] is not None]
    selected_nmse = [task["selected_test"]["nmse"] for task in tasks if task["selected_test"] is not None]
    return {
        "tasks": len(tasks),
        "candidates": len(candidates),
        "valid_candidate_fraction": float(np.mean([candidate["score"]["valid"] for candidate in candidates])),
        "mean_all8_test_coverage_1pct": float(
            np.mean([candidate["test"]["coverage_1pct"] if candidate["test"] else 0 for candidate in candidates])
        ),
        "mean_selected_test_coverage_1pct": float(
            np.mean([task["selected_test"]["coverage_1pct"] if task["selected_test"] else 0 for task in tasks])
        ),
        "mean_all8_test_nmse": float(np.mean(finite_nmse)) if len(finite_nmse) == len(candidates) else None,
        "mean_valid_candidates_test_nmse": float(np.mean(finite_nmse)) if finite_nmse else None,
        "mean_selected_test_nmse": float(np.mean(selected_nmse)) if len(selected_nmse) == len(tasks) else None,
        "candidates_without_test_metrics": len(candidates) - len(finite_nmse),
        "tasks_without_selected_formula": sum(task["selected_sample"] is None for task in tasks),
        "tasks_selected_test_failure": sum(
            task["selected_sample"] is not None and task["selected_test"] is None for task in tasks
        ),
        "truncated_candidates": sum(candidate["finish_reason"] == "length" for candidate in candidates),
        "thinking_unclosed_candidates": sum(not candidate["thinking_closed"] for candidate in candidates),
    }


def evaluate_rollouts(dataset_root: Path, response: dict, output: Path) -> dict:
    """Score eight candidates, persist validation selections, then evaluate test rows once.

    Invalid/truncated candidates contribute zero to all-eight coverage. Their NMSE
    is undefined, so the all-eight NMSE is null when any candidate is invalid; the
    separately named valid-candidate NMSE always includes its denominator count.
    """
    dataset_root, output = Path(dataset_root), Path(output)
    tasks = matrix_tasks.load_rows(dataset_root, "pilot_eval")
    rows = _verify_response(response, tasks)
    if (output / "selections.json").exists() or (output / "summary.json").exists():
        raise FileExistsError("Evaluation output already contains committed results")
    reward = matrix_reward.MatrixReward(dataset_root)
    results = []
    for index, task in enumerate(tasks):
        candidates = []
        for row in rows[index * SAMPLES : (index + 1) * SAMPLES]:
            if row["finish_reason"] != "eos" or not row["thinking_closed"]:
                score = {
                    "task_id": task["id"],
                    **matrix_reward.invalid_result(
                        task["task_partition"],
                        "invalid_framing",
                        "Completion requires closed thinking and sampled EOS",
                    ),
                }
            else:
                score = reward.score(row["final_answer"], task["id"], for_training=False)
            candidates.append(
                {
                    "sample": row["sample"],
                    "finish_reason": row["finish_reason"],
                    "thinking_closed": row["thinking_closed"],
                    "score": score,
                }
            )
        valid = [candidate for candidate in candidates if candidate["score"]["valid"]]
        chosen = (
            max(valid, key=lambda candidate: (candidate["score"]["reward"], -candidate["sample"])) if valid else None
        )
        results.append(
            {
                "task_id": task["id"],
                "task_partition": task["task_partition"],
                "selected_sample": chosen["sample"] if chosen else None,
                "candidates": candidates,
            }
        )
    provenance = {
        "dataset_manifest_sha256": matrix_tasks.file_sha256(dataset_root / "manifest.json"),
        "pilot_jsonl_sha256": matrix_tasks.file_sha256(dataset_root / "pilot_eval.jsonl"),
        "response_sha256": _sha(response),
        "model": response.get("model"),
        "revision": response.get("revision"),
        "policy_step": response.get("policy_step"),
        "adapter_files_sha256": response.get("adapter_files_sha256"),
        "samples_per_task": SAMPLES,
        "selection_rule": "Maximum hidden-valid reward among valid formulas; ties choose lowest sample index",
    }
    output.mkdir(parents=True, exist_ok=True)
    # This durable write is the boundary: no evaluate_fitted call occurs before it.
    matrix_tasks.write_json(output / "selections.json", {"provenance": provenance, "tasks": results})
    for task in results:
        for candidate in task["candidates"]:
            fit = candidate["score"]["fit"]
            candidate["test"] = None
            candidate["test_status"] = "invalid_candidate"
            if fit is not None:
                try:
                    candidate["test"] = reward.evaluate_fitted(fit, task["task_id"], split="test")
                    candidate["test_status"] = "evaluated"
                except (ValueError, FloatingPointError, OverflowError) as error:
                    candidate["test_status"] = "test_numerical_failure"
                    candidate["test_error"] = str(error)
        selected = task["selected_sample"]
        task["selected_test"] = task["candidates"][selected]["test"] if selected is not None else None
        task["selected_expression"] = (
            task["candidates"][selected]["score"]["expression"] if selected is not None else None
        )
        task["family_audit_only"] = reward.manifest["source_audit_not_for_prompts"][task["task_id"]]["family"]
        task["mean_all8_test_coverage_1pct"] = float(
            np.mean(
                [candidate["test"]["coverage_1pct"] if candidate["test"] else 0 for candidate in task["candidates"]]
            )
        )
    summary = {
        "provenance": provenance,
        "selections_sha256": matrix_tasks.file_sha256(output / "selections.json"),
        "coverage_rule": "abs(error)<=0.01*max(abs(y),0.001*RMS(y_fit),1e-12)",
        "coverage_label": "Stabilized 1% relative-error coverage, not arithmetic exact-answer accuracy",
        "invalid_nmse_policy": "Invalid candidate NMSE is undefined; all-eight NMSE is null when any candidate is invalid",
        "all_tasks": _aggregate(results),
        "by_task_partition": {
            partition: _aggregate([task for task in results if task["task_partition"] == partition])
            for partition in sorted({task["task_partition"] for task in results})
        },
        "status_counts": dict(
            Counter(candidate["score"]["status"] for task in results for candidate in task["candidates"])
        ),
        "test_status_counts": dict(
            Counter(candidate["test_status"] for task in results for candidate in task["candidates"])
        ),
        "tasks": results,
    }
    matrix_tasks.write_json(output / "summary.json", summary)
    return summary
