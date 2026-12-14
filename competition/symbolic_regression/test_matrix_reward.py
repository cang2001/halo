"""Meaningful row/task leakage and continuous reward checks without model execution."""

import json
from copy import deepcopy

import numpy as np
import pytest

from competition.symbolic_regression import equations, matrix_reward

pytest_plugins = ["competition.symbolic_regression.test_matrix_tasks"]


@pytest.fixture
def polynomial_task():
    x = np.linspace(-1, 1, 240)
    split = np.full(240, "test", dtype="<U5")
    indices = np.random.default_rng(12).permutation(240)
    split[indices[:144]] = "train"
    split[indices[144:192]] = "valid"
    return {
        "metadata": {"feature_aliases": ["x0"]},
        "X": x[:, None],
        "y": 2.5 * x * x - 0.75 * x + 0.2,
        "split": split,
    }


def test_real_polynomial_constants_and_continuous_reward(polynomial_task):
    candidate = '{"expression":"c0*sq(x0)+c1*x0+c2"}'
    score = matrix_reward.score_candidate(candidate, polynomial_task, "train")
    assert score["valid"] and score["reward"] > 0.98
    np.testing.assert_allclose(list(score["constants"].values()), [2.5, -0.75, 0.2], atol=1e-8)
    assert score["valid_nmse"] < 1e-16
    assert score["coverage_1pct"] == 1
    wrong = matrix_reward.score_candidate('{"expression":"x0"}', polynomial_task, "train")
    assert wrong["valid"] and 0 < wrong["reward"] < score["reward"]
    assert wrong["constants"] == {}  # No implicit Lasso/linear prediction head.
    assert "test_nmse" not in score and "test_nmse" not in score["fit"]


def test_test_rows_never_affect_prompt_fit_reward_or_coverage(polynomial_task):
    completion = '{"expression":"c0*sq(x0)+c1*x0+c2"}'
    original = matrix_reward.score_candidate(completion, polynomial_task, "train")
    changed = deepcopy(polynomial_task)
    test = changed["split"] == "test"
    changed["X"][test] = np.nan
    changed["y"][test] = np.nan
    assert matrix_reward.score_candidate(completion, changed, "train") == original


def test_reward_labels_do_not_fit_coefficients(polynomial_task):
    completion = '{"expression":"c0*sq(x0)+c1*x0+c2"}'
    original = matrix_reward.score_candidate(completion, polynomial_task, "train")
    changed = deepcopy(polynomial_task)
    changed["y"][changed["split"] == "valid"] += 10
    scored = matrix_reward.score_candidate(completion, changed, "train")
    assert scored["constants"] == original["constants"]
    assert scored["train_nmse"] == original["train_nmse"]
    assert scored["relative_error_floor"] == original["relative_error_floor"]
    assert scored["reward"] < original["reward"] and scored["coverage_1pct"] == 0


@pytest.mark.parametrize("partition", ["validation", "held_out"])
def test_task_holdouts_rejected_before_parsing_or_fitting(polynomial_task, monkeypatch, partition):
    def forbidden(*args, **kwargs):
        raise AssertionError("Fitter must not see task holdouts during training")

    monkeypatch.setattr(equations, "fit_expression", forbidden)
    with pytest.raises(ValueError, match="cannot enter GRPO"):
        matrix_reward.score_candidate("malformed", polynomial_task, partition)


@pytest.mark.parametrize(
    "completion",
    [
        'The answer is {"expression":"x0"}',
        '{"expression":"x0","expression":"0"}',
        '{"expression":"__import__(x0)"}',
        '{"expression":"x0[0]"}',
        '{"expression":"x0**2"}',
        '{"expression":"x99"}',
        '{"expression":"c6*x0"}',
        "<think>reasoning</think>0",
    ],
)
def test_invalid_candidates_receive_zero_without_test_evaluation(polynomial_task, monkeypatch, completion):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid candidates must not be evaluated")

    monkeypatch.setattr(equations, "evaluate_expression", forbidden)
    result = matrix_reward.score_candidate(completion, polynomial_task, "train")
    assert not result["valid"] and result["reward"] == 0 and result["coverage_1pct"] == 0
    assert result["fit"] is None


def test_near_zero_coverage_has_fit_only_floor():
    result = matrix_reward.coverage_metrics([5e-6, 2e-5, 1.005, 1.02], [0, 0, 1, 1], [1, -1])
    assert result["relative_error_floor"] == 0.001
    assert result["coverage_1pct"] == 0.5
    all_zero = matrix_reward.coverage_metrics([0, 1e-13], [0, 0], [0, 0])
    assert all_zero["relative_error_floor"] == 1e-12 and all_zero["coverage_1pct"] == 0.5


def test_group_diagnostics_keep_invalid_and_duplicate_samples(polynomial_task):
    good = matrix_reward.score_candidate('{"expression":"c0*sq(x0)+c1*x0+c2"}', polynomial_task, "train")
    invalid = matrix_reward.score_candidate("invalid", polynomial_task, "train")
    records = [good] * 4 + [invalid] * 4 + [invalid] * 8
    result = matrix_reward.group_diagnostics(records, ["a"] * 8 + ["b"] * 8)
    assert result["valid_fraction"] == result["nonzero_reward_fraction"] == 0.25
    assert result["nonzero_variance_group_fraction"] == 0.5
    assert result["mean_group_reward_variance"] > 0
    assert result["unique_valid_structures_per_group"] == [1, 0]
    with pytest.raises(ValueError, match="complete"):
        matrix_reward.group_diagnostics(records[:-1], ["a"] * 15)
    with pytest.raises(ValueError, match="one matrix task"):
        matrix_reward.group_diagnostics(records, ["a", "b"] * 8)


def test_class_partition_guard_cache_and_explicit_test_evaluation(prepared_dataset, monkeypatch):
    reward = matrix_reward.MatrixReward(prepared_dataset)
    train = "matrix-00000"
    first = reward.score('{"expression":"x0"}', train)
    duplicate = reward.score('```json\n{"expression":" (x0) "}\n```', train)
    assert first["structural_key"] == duplicate["structural_key"]
    assert first["reward"] == duplicate["reward"] and len(reward.cache) == 1
    with pytest.raises(ValueError, match="cannot enter GRPO"):
        reward.score("invalid", "matrix-00001")
    with pytest.raises(ValueError, match="partition differs"):
        reward(['{"expression":"x0"}'], [train], ["held_out"])
    # Candidate scoring uses only valid; evaluating test is an explicit separate operation.
    split_calls = []
    original = equations.evaluate_expression

    def tracked(fit, task, split="test"):
        split_calls.append(split)
        return original(fit, task, split)

    monkeypatch.setattr(equations, "evaluate_expression", tracked)
    candidate = reward.score('{"expression":"sq(x0)"}', "matrix-00001", for_training=False)
    assert split_calls == ["valid"]
    metrics = reward.evaluate_fitted(candidate["fit"], "matrix-00001")
    assert split_calls == ["valid", "test"] and metrics["n_rows"] == 48
    with pytest.raises(ValueError, match="another matrix task"):
        reward.evaluate_fitted(candidate["fit"], train)
    values = reward([[{"role": "assistant", "content": '{"expression":"x0"}'}]], [train], ["train"])
    assert values == [first["reward"]]


def test_reward_verifies_numeric_artifact_bytes_before_first_use(prepared_dataset):
    path = prepared_dataset / "tasks/matrix-00000/y.npy"
    path.write_bytes(path.read_bytes() + b"changed")
    reward = matrix_reward.MatrixReward(prepared_dataset)
    with pytest.raises(ValueError, match="hash mismatch"):
        reward.score(json.dumps({"expression": "x0"}), "matrix-00000")
