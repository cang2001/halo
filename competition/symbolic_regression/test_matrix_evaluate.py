"""Verify validation-only candidate selection is committed before row-level test scoring."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from competition.symbolic_regression import matrix_evaluate, matrix_reward, matrix_tasks

pytest_plugins = ["competition.symbolic_regression.test_matrix_tasks"]


@pytest.fixture
def opposing_dataset(source_dataset, tmp_path):
    """Validation prefers zero; test prefers one. Fitting normalization is unchanged."""
    manifest = json.loads((source_dataset / "manifest.json").read_text())
    for entry in manifest["tasks"]:
        directory = source_dataset / entry["path"]
        metadata = json.loads((directory / "task.json").read_text())
        y = np.load(directory / "y.npy", allow_pickle=False)
        y[144:192] = 0
        y[192:] = metadata["y_scale"]
        np.save(directory / "y.npy", y, allow_pickle=False)
        entry["hashes"]["y.npy"] = matrix_tasks.file_sha256(directory / "y.npy")
    matrix_tasks.write_json(source_dataset / "manifest.json", manifest)
    output = tmp_path / "opposing"
    matrix_tasks.prepare(source_dataset, output)
    return output


@pytest.fixture
def rollout(opposing_dataset):
    tasks = matrix_tasks.load_rows(opposing_dataset, "pilot_eval")
    response = {"rows": [], "rendered_prompts": [], "model": "fixture", "revision": "fixture"}
    for task in tasks:
        encoded = json.dumps(task["prompt"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        response["rendered_prompts"].append(
            {"id": task["id"], "messages_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
        )
        for sample in range(8):
            response["rows"].append(
                {
                    "id": task["id"],
                    "sample": sample,
                    "thinking_closed": True,
                    "finish_reason": "eos",
                    "final_answer": json.dumps({"expression": str(sample)}) if sample < 2 else "invalid",
                }
            )
    # A syntactically valid truncated completion still receives no formula reward.
    response["rows"][2].update(finish_reason="length", final_answer='{"expression":"1"}')
    response["rows"][3].update(thinking_closed=False, final_answer='{"expression":"1"}')
    return response


def test_selection_saved_before_test_and_invalids_keep_all_eight_denominator(
    opposing_dataset, rollout, tmp_path, monkeypatch
):
    output = tmp_path / "evaluation"
    original = matrix_reward.MatrixReward.evaluate_fitted
    calls = []

    def tracked(self, fit, task_id, split="test"):
        committed = json.loads((output / "selections.json").read_text())
        assert all(task["selected_sample"] == 0 for task in committed["tasks"])
        assert all("test" not in candidate for task in committed["tasks"] for candidate in task["candidates"])
        calls.append(task_id)
        return original(self, fit, task_id, split)

    monkeypatch.setattr(matrix_reward.MatrixReward, "evaluate_fitted", tracked)
    summary = matrix_evaluate.evaluate_rollouts(opposing_dataset, rollout, output)
    assert len(calls) == 4  # Only the two valid candidates per task; never score invalid/truncated candidates.
    assert summary["all_tasks"]["mean_all8_test_coverage_1pct"] == 1 / 8
    assert summary["all_tasks"]["mean_selected_test_coverage_1pct"] == 0
    assert summary["all_tasks"]["valid_candidate_fraction"] == 2 / 8
    assert summary["all_tasks"]["mean_all8_test_nmse"] is None
    assert summary["all_tasks"]["candidates_without_test_metrics"] == 12
    assert all(task["selected_expression"] == "0" for task in summary["tasks"])
    assert (output / "summary.json").exists()
    with pytest.raises(FileExistsError):
        matrix_evaluate.evaluate_rollouts(opposing_dataset, rollout, output)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "order", "prompt"])
def test_rollout_coverage_and_prompt_provenance_rejected(opposing_dataset, rollout, tmp_path, mutation):
    response = deepcopy(rollout)
    if mutation == "missing":
        response["rows"].pop()
    elif mutation == "duplicate":
        response["rows"][1] = response["rows"][0]
    elif mutation == "order":
        response["rows"].reverse()
    else:
        response["rendered_prompts"][0]["messages_sha256"] = "wrong"
    output = tmp_path / mutation
    with pytest.raises(ValueError):
        matrix_evaluate.evaluate_rollouts(opposing_dataset, response, output)
    assert not output.exists()


def test_all_invalid_never_evaluates_test(opposing_dataset, rollout, tmp_path, monkeypatch):
    for row in rollout["rows"]:
        row["final_answer"] = "invalid"

    def forbidden(*args, **kwargs):
        raise AssertionError("No valid candidate exists for test scoring")

    monkeypatch.setattr(matrix_reward.MatrixReward, "evaluate_fitted", forbidden)
    summary = matrix_evaluate.evaluate_rollouts(opposing_dataset, rollout, tmp_path / "invalid")
    assert summary["all_tasks"]["mean_all8_test_coverage_1pct"] == 0
    assert summary["all_tasks"]["mean_selected_test_coverage_1pct"] == 0
    assert summary["all_tasks"]["tasks_without_selected_formula"] == 2


def test_test_overflow_never_changes_selected_candidate(opposing_dataset, rollout, tmp_path, monkeypatch):
    original = matrix_reward.MatrixReward.evaluate_fitted

    def overflow(self, fit, task_id, split="test"):
        if fit["expression"] == "0":
            raise ValueError("Equation produced nonfinite predictions")
        return original(self, fit, task_id, split)

    monkeypatch.setattr(matrix_reward.MatrixReward, "evaluate_fitted", overflow)
    summary = matrix_evaluate.evaluate_rollouts(opposing_dataset, rollout, tmp_path / "overflow")
    assert all(task["selected_sample"] == 0 and task["selected_test"] is None for task in summary["tasks"])
    assert summary["all_tasks"]["tasks_without_selected_formula"] == 0
    assert summary["all_tasks"]["tasks_selected_test_failure"] == 2
    assert summary["test_status_counts"]["test_numerical_failure"] == 2
    assert summary["all_tasks"]["mean_selected_test_coverage_1pct"] == 0
    assert summary["all_tasks"]["truncated_candidates"] == 1
    assert summary["all_tasks"]["thinking_unclosed_candidates"] == 1
