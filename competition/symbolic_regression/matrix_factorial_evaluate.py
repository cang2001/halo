"""Disjoint validation and final evaluation for the four-cell matrix experiment."""

from collections import Counter
from pathlib import Path

import numpy as np

from competition.symbolic_regression import matrix_evaluate, matrix_factorial_protocol, matrix_reward, matrix_tasks


def _valid_aggregate(tasks: list[dict]) -> dict:
    candidates = [candidate for task in tasks for candidate in task["candidates"]]
    scores = [candidate["score"] for candidate in candidates]
    selected = [
        task["candidates"][task["selected_sample"]]["score"] if task["selected_sample"] is not None else None
        for task in tasks
    ]
    finite = [score["valid_nmse"] for score in scores if score["valid"]]
    return {
        "tasks": len(tasks),
        "candidates": len(candidates),
        "mean_all8_valid_reward": float(np.mean([score["reward"] for score in scores])),
        "mean_all8_valid_coverage_1pct": float(np.mean([score["coverage_1pct"] for score in scores])),
        "mean_selected_valid_reward": float(np.mean([score["reward"] if score else 0 for score in selected])),
        "mean_selected_valid_coverage_1pct": float(
            np.mean([score["coverage_1pct"] if score else 0 for score in selected])
        ),
        "valid_candidate_fraction": float(np.mean([score["valid"] for score in scores])),
        "mean_all8_valid_nmse": float(np.mean(finite)) if len(finite) == len(scores) else None,
        "mean_valid_candidates_valid_nmse": float(np.mean(finite)) if finite else None,
        "candidates_without_valid_metrics": len(scores) - len(finite),
        "tasks_without_selected_formula": sum(score is None for score in selected),
        "truncated_candidates": sum(candidate["finish_reason"] == "length" for candidate in candidates),
        "thinking_unclosed_candidates": sum(not candidate["thinking_closed"] for candidate in candidates),
    }


def evaluate_rollouts(
    dataset_root: Path, protocol_root: Path, response: dict, output: Path, *, stage: str, cell: str
) -> dict:
    """Checkpoint/preflight score only valid rows; final selections precede all test scoring."""
    if stage not in {"preflight", "checkpoint", "final"} or cell not in matrix_factorial_protocol.CELLS:
        raise ValueError("Unknown factorial evaluation stage or cell")
    if stage == "preflight" and cell not in {"original", "cookbook_sft"}:
        raise ValueError("Preflight compares the two untrained starting policies")
    dataset_root, protocol_root, output = Path(dataset_root), Path(protocol_root), Path(output)
    protocol = matrix_factorial_protocol.load_protocol(dataset_root, protocol_root)
    if cell not in protocol["cells"]:
        raise ValueError("Evaluation cell was not requested by the frozen protocol")
    tasks = matrix_factorial_protocol.load_protocol_rows(dataset_root, protocol_root, stage=stage)
    if (response.get("model"), response.get("revision")) != (protocol["model"], protocol["revision"]):
        raise ValueError("Factorial response uses a different pinned model")
    rows = matrix_evaluate._verify_response(response, tasks)
    expected_seed = protocol["protocol"]["stage_seeds"][stage]
    for index, row in enumerate(rows):
        if row.get("seed") != expected_seed + index // 8:
            raise ValueError("Factorial response differs from its fixed matched sampling seed")
    if (output / "selections.json").exists() or (output / "summary.json").exists():
        raise FileExistsError("Factorial evaluation output already contains committed results")
    scorer = matrix_reward.MatrixReward(dataset_root)
    results, records, task_ids = [], [], []
    for index, task in enumerate(tasks):
        candidates = []
        for row in rows[index * 8 : (index + 1) * 8]:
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
                score = scorer.score(row["final_answer"], task["id"], for_training=False)
            candidates.append(
                {
                    "sample": row["sample"],
                    "finish_reason": row["finish_reason"],
                    "thinking_closed": row["thinking_closed"],
                    "score": score,
                }
            )
            records.append(score)
            task_ids.append(task["id"])
        valid = [candidate for candidate in candidates if candidate["score"]["valid"]]
        chosen = (
            max(valid, key=lambda candidate: (candidate["score"]["reward"], -candidate["sample"])) if valid else None
        )
        results.append(
            {
                "task_id": task["id"],
                "task_partition": task["task_partition"],
                "selected_sample": chosen["sample"] if chosen else None,
                "selected_expression": chosen["score"]["expression"] if chosen else None,
                "family_audit_only": protocol["family_audit_not_for_prompts"][task["id"]],
                "candidates": candidates,
            }
        )
    provenance = {
        "stage": stage,
        "cell": cell,
        "protocol_manifest_sha256": matrix_tasks.file_sha256(protocol_root / "manifest.json"),
        "dataset_manifest_sha256": protocol["dataset_manifest_sha256"],
        "stage_jsonl_sha256": protocol["splits"][stage]["sha256"],
        "response_sha256": matrix_evaluate._sha(response),
        "model": response["model"],
        "revision": response["revision"],
        "policy_step": response.get("policy_step"),
        "adapter_path": response.get("adapter_path"),
        "adapter_files_sha256": response.get("adapter_files_sha256"),
        "seed": expected_seed,
        "samples_per_task": 8,
        "selection_rule": protocol["protocol"]["candidate_selection"],
    }
    output.mkdir(parents=True, exist_ok=True)
    matrix_tasks.write_json(output / "selections.json", {"provenance": provenance, "tasks": results})
    if stage == "final":
        for task in results:
            for candidate in task["candidates"]:
                candidate.update(test=None, test_status="invalid_candidate")
                fit = candidate["score"]["fit"]
                if fit is not None:
                    try:
                        candidate["test"] = scorer.evaluate_fitted(fit, task["task_id"], split="test")
                        candidate["test_status"] = "evaluated"
                    except (ValueError, FloatingPointError, OverflowError) as error:
                        candidate.update(test_status="test_numerical_failure", test_error=str(error))
            selected = task["selected_sample"]
            task["selected_test"] = task["candidates"][selected]["test"] if selected is not None else None
            task["mean_all8_test_coverage_1pct"] = float(
                np.mean(
                    [
                        candidate["test"]["coverage_1pct"] if candidate["test"] else 0
                        for candidate in task["candidates"]
                    ]
                )
            )
    aggregate = matrix_evaluate._aggregate if stage == "final" else _valid_aggregate
    summary = {
        "provenance": provenance,
        "all_tasks": aggregate(results),
        "by_task_partition": {
            partition: aggregate([task for task in results if task["task_partition"] == partition])
            for partition in sorted({task["task_partition"] for task in results})
        },
        "group_diagnostics": matrix_reward.group_diagnostics(records, task_ids, group_size=8),
        "status_counts": dict(Counter(record["status"] for record in records)),
        "selections_sha256": matrix_tasks.file_sha256(output / "selections.json"),
        "coverage_rule": protocol["protocol"]["coverage_rule"],
        "coverage_label": "Stabilized 1% relative-error coverage; invalid or truncated candidates count as zero",
        "checkpoint_selection_metric": "mean_all8_valid_reward" if stage != "final" else None,
        "test_rows_scored": stage == "final",
        "tasks": results,
    }
    if stage == "final":
        summary["test_status_counts"] = dict(
            Counter(candidate["test_status"] for task in results for candidate in task["candidates"])
        )
    matrix_tasks.write_json(output / "summary.json", summary)
    return summary
