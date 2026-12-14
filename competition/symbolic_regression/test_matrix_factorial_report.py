"""Partial-cell and matched-comparison checks for the host-only factorial report."""

import json

import pytest

from competition.symbolic_regression import matrix_factorial_report as report


def write_cell(root, cell, value, protocol_hash="frozen", *, model="Qwen/Qwen3-32B", revision="frozen-model"):
    tasks = [
        {
            "task_id": f"matrix-{index:05d}",
            "task_partition": "validation" if index < 6 else "held_out",
            "family_audit_only": f"family-{index}",
            "selected_test": {"coverage_1pct": value},
            "mean_all8_test_coverage_1pct": value / 2,
            "selected_expression": "x0",
        }
        for index in range(12)
    ]
    stats = {
        "tasks": 12,
        "candidates": 96,
        "valid_candidate_fraction": 1,
        "mean_all8_test_coverage_1pct": value / 2,
        "mean_selected_test_coverage_1pct": value,
        "mean_all8_test_nmse": 0.1,
        "mean_valid_candidates_test_nmse": 0.1,
        "candidates_without_test_metrics": 0,
    }
    value = {
        "provenance": {
            "stage": "final",
            "cell": cell,
            "protocol_manifest_sha256": protocol_hash,
            "dataset_manifest_sha256": "dataset",
            "model": model,
            "revision": revision,
            "seed": 20361214,
            "samples_per_task": 8,
        },
        "test_rows_scored": True,
        "tasks": tasks,
        "all_tasks": stats,
        "by_task_partition": {"validation": stats, "held_out": stats},
        "test_status_counts": {"evaluated": 96},
    }
    path = root / "evaluations" / cell
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(value))


def test_missing_cells_remain_missing_and_are_not_zero(tmp_path):
    write_cell(tmp_path, "original", 0.2)
    built = report.write_report(tmp_path, plot=False)
    assert built["missing_cells"] == ["cookbook_sft", "grpo_only", "sft_grpo"]
    assert built["comparisons"]["grpo_effect_without_sft"]["selected_coverage"] is None
    text = (tmp_path / "RESULTS.txt").read_text()
    assert "PARTIAL / INCOMPLETE" in text and "GRPO only: missing" in text
    assert "20.000%" in text and "10.000%" in text
    assert text.index("Validation-selected candidate") < text.index("Mean across all eight candidates")
    assert "Primary target: 95%" in text


def test_paired_four_cell_interaction_uses_matched_tasks(tmp_path):
    for cell, value in zip(report.CELLS, (0.1, 0.3, 0.2, 0.7), strict=True):
        write_cell(tmp_path, cell, value)
    (tmp_path / "result.json").write_text(json.dumps({"completed": True}))
    built = report.build_report(tmp_path)
    interaction = built["comparisons"]["interaction"]["selected_coverage"]
    assert interaction["delta"] == pytest.approx(0.3)
    assert interaction["task_bootstrap_95pct"] == pytest.approx([0.3, 0.3])
    assert interaction["tasks"] == 12 and built["status"] == "COMPLETED"
    assert built["comparisons"]["grpo_effect_after_sft"]["selected_coverage"]["delta"] == pytest.approx(0.4)


def test_mismatched_protocols_are_not_compared(tmp_path):
    write_cell(tmp_path, "original", 0.1)
    write_cell(tmp_path, "cookbook_sft", 0.3, protocol_hash="different")
    with pytest.raises(ValueError, match="differ in frozen"):
        report.build_report(tmp_path)


def test_training_steps_and_budget_remain_observed_metadata(tmp_path):
    training = {
        "optimizer_steps": 64,
        "actual_updates": 64,
        "best_step": 32,
        "selected_initial_policy": False,
        "last_validation_step": 64,
        "last_validated": True,
        "elapsed_seconds": 1200,
        "stop_reason": "arm_wall_budget",
        "convergence_claim": False,
    }
    directory = tmp_path / "training/grpo_only"
    directory.mkdir(parents=True)
    (directory / "training_result.json").write_text(json.dumps(training))
    (tmp_path / "launch.json").write_text(
        json.dumps(
            {
                "created_at_unix": 1000,
                "budget_contract": {
                    "budget_dollars": 100,
                    "hourly_cost_ceiling_with_margin": 20,
                    "storage_network_and_shutdown_reserve_dollars": 5,
                },
            }
        )
    )
    (tmp_path / "status.json").write_text(json.dumps({"finished_at_unix": 2800, "returncode": 1}))
    built = report.build_report(tmp_path)
    assert built["wall_seconds"] == 1800 and built["conservative_cost_upper_estimate"] == 15
    text = report.render_text(built)
    assert "actual_updates: 64" in text and "best_step: 32" in text and "arm_wall_budget" in text
    assert "not evidence that training converged" in text


def test_completed_14b_sequence_does_not_require_unrequested_grpo_only(tmp_path):
    expected = ["original", "cookbook_sft", "sft_grpo"]
    for cell, value in zip(expected, (0.1, 0.3, 0.7), strict=True):
        write_cell(tmp_path, cell, value, model="Qwen/Qwen3-14B", revision="pinned-14b")
    (tmp_path / "result.json").write_text(json.dumps({
        "completed": True,
        "expected_cells": expected,
        "model": "Qwen/Qwen3-14B",
        "revision": "pinned-14b",
    }))
    built = report.write_report(tmp_path, plot=False)
    assert built["status"] == "COMPLETED" and built["missing_cells"] == []
    assert built["not_requested_cells"] == ["grpo_only"]
    assert list(built["training"]) == ["sft_grpo"]
    assert built["comparisons"]["grpo_effect_after_sft"]["selected_coverage"]["delta"] == pytest.approx(0.4)
    assert built["comparisons"]["interaction"]["selected_coverage"] is None
    text = report.render_text(built)
    assert "3-cell Qwen3-14B" in text and "Qwen3-32B" not in text
    assert "GRPO only: not requested" in text and "GRPO only: missing" not in text


def test_incomplete_sequence_retains_requested_missing_cell(tmp_path):
    write_cell(tmp_path, "original", 0.1, model="Qwen/Qwen3-14B")
    write_cell(tmp_path, "cookbook_sft", 0.3, model="Qwen/Qwen3-14B")
    (tmp_path / "result.json").write_text(json.dumps({
        "completed": True, "expected_cells": ["original", "cookbook_sft", "sft_grpo"],
        "model": "Qwen/Qwen3-14B",
    }))
    built = report.build_report(tmp_path)
    assert built["status"] == "PARTIAL / INCOMPLETE"
    assert built["missing_cells"] == ["sft_grpo"]


def test_declared_14b_report_rejects_32b_artifacts(tmp_path):
    write_cell(tmp_path, "original", 0.1)
    (tmp_path / "result.json").write_text(json.dumps({"model": "Qwen/Qwen3-14B"}))
    with pytest.raises(ValueError, match="declared model"):
        report.build_report(tmp_path)


def test_sequence_report_rejects_unrequested_training_cell_artifacts(tmp_path):
    write_cell(tmp_path, "grpo_only", 0.2)
    (tmp_path / "result.json").write_text(json.dumps({"expected_cells": ["original", "cookbook_sft", "sft_grpo"]}))
    with pytest.raises(ValueError, match="unrequested"):
        report.build_report(tmp_path)


def test_failed_14b_run_before_evaluation_uses_frozen_launch_identity(tmp_path):
    expected = ["original", "cookbook_sft", "sft_grpo"]
    (tmp_path / "launch.json").write_text(json.dumps({
        "run_id": "failed-before-evaluation",
        "model": "Qwen/Qwen3-14B",
        "revision": "pinned-14b",
        "expected_cells": expected,
    }))
    (tmp_path / "result.json").write_text(json.dumps({"completed": False, "error": "initialization failed"}))
    (tmp_path / "status.json").write_text(json.dumps({"terminal": True, "returncode": 1}))
    built = report.write_report(tmp_path, plot=False)
    assert built["model"] == "Qwen/Qwen3-14B" and built["revision"] == "pinned-14b"
    assert built["status"] == "PARTIAL / INCOMPLETE" and built["cells"] == {}
    assert built["expected_cells"] == built["missing_cells"] == expected
    assert built["not_requested_cells"] == ["grpo_only"]
    text = (tmp_path / "RESULTS.txt").read_text()
    assert "3-cell Qwen3-14B" in text and "Qwen3-32B" not in text
    assert "GRPO only: not requested" in text
