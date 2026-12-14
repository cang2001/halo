"""Check complete-equation fitting, protected syntax and separation of fitting and evaluation labels."""

from copy import deepcopy

import numpy as np
import pytest

from competition.symbolic_regression.equations import evaluate_expression, fit_expression, parse_completion


@pytest.fixture
def polynomial_task():
    x = np.linspace(-1, 2, 90)
    return {
        "metadata": {"feature_aliases": ["x0"]},
        "X": x[:, None],
        "y": 2.5 * x**2 - 0.75 * x + 0.2,
        "split": np.array(["train"] * 50 + ["valid"] * 20 + ["test"] * 20),
    }


@pytest.mark.parametrize(
    "completion",
    ['{"expression":"c0*sq(x0)+c1"}', '```json\n{"expression":"c0*sq(x0)+c1"}\n```'],
)
def test_read_one_complete_expression(completion):
    assert parse_completion(completion) == "c0*sq(x0)+c1"


@pytest.mark.parametrize(
    "completion",
    [
        '{"expression":"x0"} trailing text',
        '{"expression":"x0","expression":"x1"}',
        '{"expression":"x0","features":[]}',
        '["x0"]',
        '{"expression":null}',
        '{"expression":"__import__(x0)"}',
        '{"expression":"x0**2"}',
        '```json\n{"expression":"x0"}\n```\nextra',
    ],
)
def test_malformed_completions_raise(completion):
    with pytest.raises(ValueError):
        parse_completion(completion)


def test_fit_proposed_polynomial_constants(polynomial_task):
    fit = fit_expression("c0*sq(x0)+c1*x0+c2", polynomial_task)
    assert fit["valid"]
    np.testing.assert_allclose(list(fit["constants"].values()), [2.5, -0.75, 0.2], atol=1e-6)
    assert fit["train_nmse"] < 1e-12
    assert fit["valid_nmse"] < 1e-12
    assert evaluate_expression(fit, polynomial_task)["nmse"] < 1e-12
    assert "test_nmse" not in fit
    assert "predictions" not in fit


def test_no_implicit_affine_or_raw_input_terms(polynomial_task):
    fit = fit_expression("sq(x0)", polynomial_task)
    assert fit["valid"]
    assert fit["constants"] == {}
    expected = np.mean((polynomial_task["X"][:50, 0] ** 2 - polynomial_task["y"][:50]) ** 2)
    assert fit["train_nmse"] == pytest.approx(expected / np.var(polynomial_task["y"][:50]))
    assert fit["train_nmse"] > 0.1


@pytest.mark.parametrize("expression", ["x1", "c6*x0", "target", "x0[0]", "np.sqrt(x0)", "x0**2"])
def test_unknown_inputs_or_operations_receive_zero_reward(expression, polynomial_task):
    fit = fit_expression(expression, polynomial_task)
    assert not fit["valid"]
    assert fit["reward"] == 0
    with pytest.raises(ValueError, match="invalid"):
        evaluate_expression(fit, polynomial_task)


def test_test_labels_and_inputs_do_not_affect_selection(polynomial_task):
    initial = fit_expression("c0*sq(x0)+c1*x0+c2", polynomial_task)
    changed = deepcopy(polynomial_task)
    changed["y"][changed["split"] == "test"] = np.nan
    changed["X"][changed["split"] == "test"] = np.nan
    assert fit_expression("c0*sq(x0)+c1*x0+c2", changed) == initial
    with pytest.raises(ValueError, match="finite"):
        evaluate_expression(initial, changed)


def test_validation_labels_do_not_fit_constants(polynomial_task):
    initial = fit_expression("c0*sq(x0)+c1*x0+c2", polynomial_task)
    changed = deepcopy(polynomial_task)
    changed["y"][changed["split"] == "valid"] += 10
    fitted = fit_expression("c0*sq(x0)+c1*x0+c2", changed)
    assert fitted["constants"] == initial["constants"]
    assert fitted["train_nmse"] == initial["train_nmse"]
    assert fitted["valid_nmse"] > initial["valid_nmse"]
    assert fitted["reward"] < initial["reward"]


def test_structural_duplicates_share_key(polynomial_task):
    first = fit_expression("c0 * sq(x0) + c1", polynomial_task)
    second = fit_expression(" (c0*sq((x0))) + (c1) ", polynomial_task)
    assert first["structural_key"] == second["structural_key"]
    assert first["constants"] == second["constants"]
    assert first["complexity"] == second["complexity"]


def test_complexity_penalizes_neutral_padding(polynomial_task):
    simple = fit_expression("x0", polynomial_task)
    padded = fit_expression("x0+0", polynomial_task)
    assert simple["valid_nmse"] == padded["valid_nmse"]
    assert padded["complexity"] == simple["complexity"] + 2
    assert simple["reward"] - padded["reward"] == pytest.approx(0.002)


def test_protected_operations_keep_existing_semantics(polynomial_task):
    polynomial_task["X"][0, 0] = 0
    fit = fit_expression("1 / x0", polynomial_task)
    assert fit["valid"]
    assert evaluate_expression(fit, polynomial_task, split="train")["predictions"][0] == 1e6


def test_evaluation_uses_frozen_training_variance(polynomial_task):
    fit = fit_expression("x0", polynomial_task)
    scored = evaluate_expression(fit, polynomial_task)
    rows = polynomial_task["split"] == "test"
    mse = np.mean((polynomial_task["X"][rows, 0] - polynomial_task["y"][rows]) ** 2)
    assert scored["mse"] == pytest.approx(mse)
    assert scored["nmse"] == pytest.approx(mse / np.var(polynomial_task["y"][:50]))


def test_nonfinite_expression_is_invalid(polynomial_task):
    fit = fit_expression("sq(sq(sq(sq(sq(exp(30))))))", polynomial_task)
    assert not fit["valid"]
    assert fit["reward"] == 0
    assert "nonfinite" in fit["error"]


def test_fitted_constants_respect_bounds(polynomial_task):
    polynomial_task["y"] = 200 * polynomial_task["X"][:, 0]
    fit = fit_expression("c0*x0", polynomial_task)
    assert fit["valid"]
    assert 99 < fit["constants"]["c0"] <= 100
    assert fit["train_nmse"] > 0
