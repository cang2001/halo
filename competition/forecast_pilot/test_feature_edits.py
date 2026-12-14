import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot.domain_formulas import formula_inputs
from competition.forecast_pilot.feature_edits import prepare_plan


@pytest.fixture
def frame():
    return pd.DataFrame({"x": [1, 2, 3, 4, 5], "xx": [1, 0, -2, 8, -3], "other": [12, 20, 3, 0, 6]})


def test_simultaneous_edits_keep_original_values_available(frame):
    actions = [["drop", "x"], ["replace", "xx", "sq(xx)"], ["add", "xx * other"]]
    plan = prepare_plan(actions, frame, arm="edit")
    assert plan == {
        "valid": True,
        "error": None,
        "actions": actions,
        "removed": ["x", "xx"],
        "formulas": ["sq(xx)", "xx * other"],
    }
    assert formula_inputs("log(xx) + sq(log)") == {"xx", "log"}


@pytest.mark.parametrize(
    "actions",
    [
        [["add", "sq(other)"], ["drop", "other"]],
        [["drop", "other"], ["replace", "other", "sq(other)"]],
        [["drop", "missing"]],
        [["replace", "x", "sq(xx)"]],
        [["replace", "x", "-2*x+1"]],
        [["add", "0*x"]],
        [["add", "sq(x)"], ["add", "4-sq(x)"]],
        [["add", "sum(x)"]],
        [["add", "sq(z)"]],
        [["add", "sq(x)"]] * 4,
        [["add", 4]],
        [["add", "sq(x)", "xx"]],
        {"drop": "x"},
    ],
)
def test_one_invalid_action_rejects_the_entire_plan(frame, actions):
    plan = prepare_plan(actions, frame, arm="edit")
    assert not plan["valid"] and plan["error"]
    assert plan["actions"] == plan["removed"] == plan["formulas"] == []


def test_add_only_and_identity(frame):
    assert prepare_plan([], frame, arm="edit")["valid"]
    assert prepare_plan([["add", "sq(x)"]], frame, arm="add")["valid"]
    assert not prepare_plan([["drop", "x"]], frame, arm="add")["valid"]
    with pytest.raises(ValueError, match="Unknown proposal arm"):
        prepare_plan([], frame, arm="something")


def test_alias_after_training_median_imputation():
    frame = pd.DataFrame({"x": [-1, 0, 1, np.nan], "observed": [1, 0, 1, 1], "empty": [np.nan] * 4})
    assert "Affine duplicate" in prepare_plan([["add", "sq(x)"]], frame, arm="add")["error"]
    assert "no finite" in prepare_plan([["add", "sqrt(empty)"]], frame, arm="add")["error"]
