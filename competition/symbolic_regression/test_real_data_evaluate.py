"""Verify whole-formula real-data metrics and strict separation of fitting, selection, and test."""

import csv
import json
from copy import deepcopy

import numpy as np
import pytest

from competition.symbolic_regression import matrix_evaluate
from competition.symbolic_regression import real_data_evaluate as evaluation
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS


@pytest.fixture
def real_panel(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = {
        "schema": "real-matrix-evaluation-v1",
        "model": "Qwen/Qwen3-14B",
        "revision": MODEL_REVISIONS["Qwen/Qwen3-14B"],
        "tasks": [{"id": "real-wine", "source_slug": "wine", "hashes": {"X.npy": "frozen"}}],
        "protocol": {"samples_per_task": 8, "seed": 123, "max_new_tokens": 8192, "max_prompt_tokens": 24576},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    rows = [{
        "id": "real-wine", "task_id": "real-wine", "task_partition": "held_out",
        "prompt": [{"role": "user", "content": "x0,y\n0,-1\n1,0\n2,1\n3,2"}],
    }]
    y = np.array([-1., 0., 1., 2., 0., 0., 1., 1., 1.])
    task = {
        "X": np.arange(9, dtype=float)[:, None],
        "y": y,
        "y_original": y * 10,
        "split": np.array(["train"] * 4 + ["valid"] * 2 + ["test"] * 3),
        "source_positions": np.arange(9),
        "source_rows": np.arange(9).astype(str),
        "groups": np.arange(9),
        "metadata": {"feature_aliases": ["x0"], "feature_scales": [1.], "y_scale": 10.},
    }
    monkeypatch.setattr(evaluation.real_data_protocol, "load_manifest", lambda root: manifest)
    monkeypatch.setattr(evaluation.real_data_protocol, "load_rows", lambda root: rows)
    monkeypatch.setattr(evaluation.real_data_protocol, "load_task", lambda root, task_id, manifest=None: task)
    response = {
        "model": manifest["model"], "revision": manifest["revision"],
        "round": "real-original", "policy_step": 0, "adapter_path": None, "adapter_files_sha256": {},
        "rendered_prompts": [{"id": "real-wine", "messages_sha256": matrix_evaluate._sha(rows[0]["prompt"])}],
        "rows": [
            {
                "id": "real-wine", "sample": sample, "seed": 123,
                "thinking_closed": True, "finish_reason": "eos",
                "final_answer": json.dumps({"expression": str(sample)}) if sample < 2 else "invalid",
            }
            for sample in range(8)
        ],
    }
    response["rows"][2].update(finish_reason="length", final_answer='{"expression":"1"}')
    response["rows"][3].update(thinking_closed=False, final_answer='{"expression":"1"}')
    return root, task, response


def test_validation_selection_is_committed_before_all_test_rows_and_original_units(
    real_panel, tmp_path, monkeypatch
):
    root, task, response = real_panel
    output = tmp_path / "scored"
    score_candidate = evaluation.matrix_reward.score_candidate
    evaluate_expression = evaluation.equations.evaluate_expression
    test_calls = []

    def fit_only(completion, fitting_task, *args, **kwargs):
        assert set(fitting_task["split"]) == {"train", "valid"}
        assert len(fitting_task["y"]) == 6
        return score_candidate(completion, fitting_task, *args, **kwargs)

    def score_test(fit, loaded, split="test"):
        if split == "test":
            selection = json.loads((output / "selections.json").read_text())
            assert selection["tasks"][0]["selected_sample"] == 0
            assert all("test" not in candidate for candidate in selection["tasks"][0]["candidates"])
            test_calls.append(fit["expression"])
        return evaluate_expression(fit, loaded, split)

    monkeypatch.setattr(evaluation.matrix_reward, "score_candidate", fit_only)
    monkeypatch.setattr(evaluation.equations, "evaluate_expression", score_test)
    summary = evaluation.evaluate_response(root, response, output, "original")
    result = summary["tasks"][0]
    assert test_calls == ["0", "1"]
    assert result["selected_sample"] == 0 and result["selected_expression"] == "0"
    assert result["selected_test"]["mse"] == 100
    assert result["selected_test"]["rmse"] == 10
    assert result["selected_test"]["nmse"] == pytest.approx(0.8)
    assert result["selected_test"]["r2"] is None
    assert result["selected_test"]["n_rows"] == result["n_test"] == 3
    assert result["candidates"][1]["test"]["mse"] == 0
    assert result["fitting_mean_baseline"]["mse"] == 25
    assert result["valid_candidates"] == result["candidates_with_test_metrics"] == 2
    assert result["all8_mean_test"]["mse"] is None
    assert result["finite_candidate_mean_test"]["mse"] == 50
    with np.load(output / result["predictions_file"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["target"], task["y_original"][-3:])
        np.testing.assert_array_equal(archive["candidate_0"], np.zeros(3))
        np.testing.assert_array_equal(archive["row_positions"], [6, 7, 8])
    with pytest.raises(FileExistsError):
        evaluation.evaluate_response(root, response, output, "original")


def test_constants_use_fitting_rows_and_test_changes_cannot_change_selection(real_panel, tmp_path):
    root, task, response = real_panel
    task["y"][:4] = 2 * task["X"][:4, 0] + 0.5
    task["y"][4:6] = 100
    task["y_original"] = task["y"] * 10
    response["rows"][0]["final_answer"] = '{"expression":"c0*x0+c1"}'
    response["rows"][1]["final_answer"] = "invalid"
    first = evaluation.evaluate_response(root, response, tmp_path / "first", "original")
    fit = first["tasks"][0]["candidates"][0]["score"]["fit"]
    assert fit["constants"]["c0"] == pytest.approx(2)
    assert fit["constants"]["c1"] == pytest.approx(0.5)
    task["y"][-3:] = [-1000, 4000, 9999]
    task["y_original"] = task["y"] * 10
    second = evaluation.evaluate_response(root, response, tmp_path / "changed_test", "original")
    assert second["tasks"][0]["selected_sample"] == first["tasks"][0]["selected_sample"]
    assert second["tasks"][0]["candidates"][0]["score"] == first["tasks"][0]["candidates"][0]["score"]
    assert second["tasks"][0]["selected_test"]["mse"] != first["tasks"][0]["selected_test"]["mse"]


@pytest.mark.parametrize("mutation", ["model", "revision", "phase", "seed", "missing", "prompt", "adapter"])
def test_wrong_model_revision_or_generation_protocol_is_rejected(real_panel, tmp_path, mutation):
    root, _, response = real_panel
    if mutation == "model":
        response.update(model="Qwen/Qwen3-32B", revision=MODEL_REVISIONS["Qwen/Qwen3-32B"])
    elif mutation == "revision":
        response["revision"] = "not-pinned"
    elif mutation == "phase":
        response["round"] = "real-sft_grpo"
    elif mutation == "seed":
        response["rows"][0]["seed"] += 1
    elif mutation == "missing":
        response["rows"].pop()
    elif mutation == "prompt":
        response["rendered_prompts"][0]["messages_sha256"] = "changed"
    else:
        response["adapter_path"] = "/unexpected/adapter"
    with pytest.raises(ValueError):
        evaluation.evaluate_response(root, response, tmp_path / "bad", "original")
    assert not (tmp_path / "bad").exists()


def test_all_invalid_test_errors_remain_undefined(real_panel, tmp_path, monkeypatch):
    root, _, response = real_panel
    for row in response["rows"]:
        row["final_answer"] = "invalid"
    evaluate_expression = evaluation.equations.evaluate_expression

    def forbid_test(fit, task, split="test"):
        assert split != "test", "Invalid formulas must not be evaluated on test rows"
        return evaluate_expression(fit, task, split)

    monkeypatch.setattr(evaluation.equations, "evaluate_expression", forbid_test)
    summary = evaluation.evaluate_response(root, response, tmp_path / "invalid", "original")
    task = summary["tasks"][0]
    assert task["selected_sample"] is None and task["selected_test"] is None
    assert task["all8_mean_test"] == dict.fromkeys(evaluation.METRICS)
    assert task["candidates_with_test_metrics"] == 0
    assert summary["all_tasks"]["mean_selected_nmse"] is None
    assert summary["all_tasks"]["tasks_without_selected_formula"] == 1


def test_selected_test_failure_never_substitutes_the_test_winner(real_panel, tmp_path, monkeypatch):
    root, _, response = real_panel
    evaluate_expression = evaluation.equations.evaluate_expression

    def fail_selected(fit, task, split="test"):
        if split == "test" and fit["expression"] == "0":
            raise ValueError("Test-domain numerical failure")
        return evaluate_expression(fit, task, split)

    monkeypatch.setattr(evaluation.equations, "evaluate_expression", fail_selected)
    summary = evaluation.evaluate_response(root, response, tmp_path / "failure", "original")
    task = summary["tasks"][0]
    assert task["selected_sample"] == 0 and task["selected_test"] is None
    assert task["candidates"][0]["test_status"] == "test_numerical_failure"
    assert task["candidates"][1]["test"]["mse"] == 0
    assert summary["all_tasks"]["selected_test_failures"] == 1
    assert summary["all_tasks"]["mean_selected_nmse"] is None


def test_r2_uses_test_variance_while_nmse_uses_fitting_variance(real_panel):
    _, task, _ = real_panel
    task["y"][-3:] = [1, 2, 3]
    task["y_original"] = task["y"] * 10
    metrics = evaluation.original_scale_metrics([10, 10, 10], task)
    assert metrics["mse"] == pytest.approx(500 / 3)
    assert metrics["nmse"] == pytest.approx((500 / 3) / 125)
    assert metrics["r2"] == pytest.approx(1 - 500 / 200)
    with pytest.raises(ValueError, match="every frozen"):
        evaluation.original_scale_metrics([10, 10], task)


def test_combined_csv_preserves_cells_and_refuses_unmatched_panels(real_panel, tmp_path):
    root, _, response = real_panel
    first = tmp_path / "original"
    evaluation.evaluate_response(root, response, first, "original")
    second = tmp_path / "sft"
    tuned = deepcopy(response)
    tuned.update(
        round="real-cookbook_sft", adapter_path="/frozen/sft",
        adapter_files_sha256={"adapter_model.safetensors": "a" * 64},
    )
    evaluation.evaluate_response(root, tuned, second, "cookbook_sft")
    paths = [first / "summary.json", second / "summary.json"]
    result = evaluation.combine_reports(paths, tmp_path / "combined")
    assert set(result["cells"]) == {"original", "cookbook_sft"}
    with (tmp_path / "combined/comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["cell"] for row in rows] == ["original", "cookbook_sft"]
    assert all(row["task"] == "wine" and float(row["mse"]) == 100 for row in rows)
    assert "original target units" in (tmp_path / "combined/RESULTS.txt").read_text()
    mismatch = json.loads(paths[1].read_text())
    mismatch["provenance"]["dataset_manifest_sha256"] = "different"
    paths[1].write_text(json.dumps(mismatch))
    with pytest.raises(ValueError, match="unmatched"):
        evaluation.combine_reports(paths, tmp_path / "mismatch")
