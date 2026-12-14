import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot.domain_formulas import compile_feature, formula_key


def test_curvature_and_protected_arithmetic_are_rowwise():
    frame = pd.DataFrame({"x": [-1.0, 0, 4], "y": [-0.0, -1e-9, 2.0]})
    np.testing.assert_allclose(compile_feature("sqrt(x) + x / y", frame), [-1e6, 0, 4])
    np.testing.assert_allclose(compile_feature("1 / y", frame), [1e6, -1e6, 0.5])
    np.testing.assert_allclose(compile_feature("log(x) + sq(pos(x))", frame), np.log([1e-6, 1e-6, 4]) + [0, 0, 16])
    assert formula_key(" (x+y) ") == formula_key("x + y")
    assert np.all(compile_feature("3", frame) == 3)


@pytest.mark.parametrize(
    "formula",
    [
        "x**2",
        "x[0]",
        "unknown(x)",
        "x and y",
        "abs(x, y)",
        "10001",
        "True",
        "-x\n+y",
        "x # other",
        "sq(" * 12 + "x" + ")" * 12,
    ],
)
def test_operations_outside_the_formula_language_raise(formula):
    with pytest.raises(ValueError):
        formula_key(formula)


def test_unknown_columns_and_overflow():
    frame = pd.DataFrame({"x": [1e300, 2.0]})
    with pytest.raises(ValueError, match="Unknown"):
        compile_feature("x + target", frame)
    np.testing.assert_allclose(compile_feature("sq(x)", frame), [np.nan, 4])
