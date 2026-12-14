"""Exercise the explicit feature language, fitted landmarks and causal lags on synthetic covariates."""

import copy
import json
import unittest

import numpy as np
import pandas as pd

from competition.forecast_pilot.kernel_features import FittedProgram, fit_program, parse_program

INPUTS = ("x", "y", "z")
FIR = ["fir", "x", [2, -1, 0.5]]
LEFT = ["rbf", ["x", FIR], 0.75]
RIGHT = ["laplace", ["y", "z"], 1.5]
LIBRARY = {
    "level": ["value", "x"],
    "filtered": ["value", ["abs", ["sub", FIR, "y"]]],
    "joint": ["kernel", ["product", LEFT, RIGHT], 50],
}


def document(features):
    return json.dumps({"version": 2, "features": features})


def panel():
    return pd.DataFrame(
        {
            "x": [3, 1, 1, 4, 1, 8, 2, 12, 5],
            "y": [2, -4, 3, 20, 4, 0, -16, 13, 5],
            "z": [0, 2, np.nan, 1, -3, 0, 5, 2, -7],
        },
        index=pd.date_range("2020-01-01", periods=9),
    )


def standardized(s, mask):
    filled = s.fillna(s[mask].median())
    return (filled - filled[mask].mean()) / filled[mask].std(ddof=0)


class KernelFeaturesTest(unittest.TestCase):
    def test_selection_expands_to_identical_construction_and_restores_state(self):
        refs = [["ref", k] for k in LIBRARY]
        selected = parse_program(document(refs), "selection", LIBRARY, INPUTS)
        built = parse_program(document([refs[0], *list(LIBRARY.values())[1:]]), "construction", LIBRARY, INPUTS)
        self.assertEqual(selected, built)
        self.assertEqual(selected, list(LIBRARY.values()))
        frame = panel()
        mask = frame.index < "2020-01-07"
        fit = fit_program(selected, frame, mask)
        actual = fit.transform(frame)
        self.assertEqual(list(actual), ["feature_1", "feature_2", "feature_3"])
        self.assertTrue(actual.index.equals(frame.index))
        state = json.loads(json.dumps(fit.to_dict(), allow_nan=False))
        self.assertEqual(state, fit_program(built, frame, mask).to_dict())
        saved = FittedProgram.from_dict(state)
        self.assertEqual(state, saved.to_dict())
        np.testing.assert_array_equal(saved.transform(frame), actual)
        selected[1][1][1][1][2][0] = 8
        self.assertEqual(LIBRARY["filtered"][1][1][1][2][0], 2)

    def test_causal_signed_filters_physical_arithmetic_and_missing_data(self):
        frame = panel()
        frame.iloc[2, 0] = np.nan
        mask = pd.Series([True] * 7 + [False] * 2, index=frame.index)
        specs = [
            ["value", FIR],
            ["value", ["abs", ["sub", FIR, "y"]]],
            ["value", ["mul", ["add", "x", "z"], ["fir", "y", [0, 0, -1]]]],
        ]
        fit = fit_program(specs, frame, mask)
        actual = fit.transform(frame)
        filtered = 2 * frame.x - frame.x.shift(1) + 0.5 * frame.x.shift(2)
        expected = [filtered, (filtered - frame.y).abs(), (frame.x + frame.z) * -frame.y.shift(2)]
        for i, raw in enumerate(expected):
            np.testing.assert_allclose(actual.iloc[:, i], standardized(raw, mask), atol=1e-14)
        # With two nonzero lag weights and a missing input, both leading and interior gaps are imputed.
        self.assertEqual(filtered[mask].notna().sum(), 2)
        self.assertTrue(np.isfinite(actual.to_numpy()).all())

    def test_training_only_statistics_anchors_and_future_perturbation(self):
        frame = panel()
        mask = np.arange(len(frame)) < 6
        specs = list(LIBRARY.values())
        fit = fit_program(specs, frame, mask)
        extended = frame.astype(float)
        extended.iloc[6:] = 1e6
        self.assertEqual(fit.to_dict(), fit_program(specs, extended, mask).to_dict())
        np.testing.assert_array_equal(fit.transform(frame).iloc[:6], fit.transform(extended).iloc[:6])
        self.assertFalse(fit.transform(frame).iloc[6:].equals(fit.transform(extended).iloc[6:]))
        extended.iloc[6:] = np.inf
        self.assertEqual(fit.to_dict(), fit_program(specs, extended, mask).to_dict())
        np.testing.assert_array_equal(fit.transform(frame.iloc[:4]), fit.transform(frame).iloc[:4])
        lagged = fit_program([["value", ["fir", "y", [0] * 6 + [1]]]], frame, mask)
        self.assertEqual(lagged.to_dict()["coordinates"][0]["scale"], 1.0)
        self.assertEqual(lagged.transform(frame).iloc[6, 0], frame.y.iloc[0])
        self.assertEqual(lagged.transform(frame.iloc[:2]).sum().iloc[0], 0.0)

    def test_stable_sparse_training_anchor_and_closed_form_composition(self):
        frame = panel()
        mask = np.array([True, False, True, True, True, False, True, False, False])
        spec = ["kernel", ["sum", ["rbf", ["x"], 0.5], RIGHT], 25]
        fit = fit_program([spec], frame, mask)
        # x on training rows sorts to positions [2,4,6,0,3]. The second row is the stable 25th percentile.
        anchor = fit.to_dict()["anchors"][0]
        self.assertEqual(anchor["position"], 4)
        self.assertEqual(anchor["index_label"], str(frame.index[4]))
        x, y, z = (standardized(frame[s], mask) for s in INPUTS)
        np.testing.assert_allclose(anchor["values"], [x.iloc[4], y.iloc[4], z.iloc[4]])
        dx, dy, dz = (s - s.iloc[4] for s in (x, y, z))
        expected = np.exp(-0.5 * (dx / 0.5) ** 2) + np.exp(-(abs(dy) + abs(dz)) / 1.5)
        np.testing.assert_allclose(fit.transform(frame).iloc[:, 0], expected)

    def test_primitive_and_composite_gram_matrices_are_psd(self):
        frame = panel()
        for kernel, diagonal in ((LEFT, 1), (RIGHT, 1), (["sum", LEFT, RIGHT], 2), (["product", LEFT, RIGHT], 1)):
            with self.subTest(kernel=kernel):
                specs = [["kernel", kernel, q] for q in (25, 50, 75)]
                fit = fit_program(specs, frame, np.ones(len(frame), dtype=bool))
                positions = [a["position"] for a in fit.to_dict()["anchors"]]
                self.assertEqual(len(set(positions)), 3)
                gram = fit.transform(frame).iloc[positions].to_numpy()
                np.testing.assert_allclose(gram, gram.T, atol=1e-14)
                np.testing.assert_allclose(gram.diagonal(), diagonal)
                self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -1e-14)

    def test_anchor_rank_retains_distinct_observations_after_rounding(self):
        frame = pd.DataFrame({"x": [1e20, 2.0, 1.0], "y": [0, 10, 30]})
        spec = ["kernel", ["rbf", ["x", "y"], 1], 25]
        fit = fit_program([spec], frame, [True] * len(frame))
        self.assertEqual(fit.to_dict()["anchors"][0]["position"], 2)

    def test_catalog_width_and_distinct_collinear_specs(self):
        frame = panel()
        names = [f"x{i}" for i in range(40)]
        wide = pd.DataFrame(dict.fromkeys(names, frame.x))
        specs = [["value", k] for k in names] + [["value", ["fir", names[0], [1]]]]
        output = fit_program(specs, wide, np.arange(len(frame)) < 5).transform(wide)
        self.assertEqual(output.shape, (len(wide), 41))
        self.assertEqual(list(output)[-1], "feature_41")
        np.testing.assert_array_equal(output.iloc[:, 0], output.iloc[:, -1])
        with self.assertRaises(ValueError):
            parse_program(document(specs), "construction", {}, names)

    def test_reject_invalid_syntax_inputs_and_duplicate_expansions(self):
        k = ["rbf", ["x"], 1]
        triple_abs = ["abs", ["abs", ["abs", "x"]]]
        valid = [["value", triple_abs], ["kernel", ["laplace", ["x"], 0.25], 75], ["kernel", ["rbf", ["y"], 4], 25]]
        self.assertEqual(parse_program(document(valid), "construction", {}, INPUTS), valid)
        invalid_values = [
            2,
            True,
            None,
            {},
            ["value"],
            ["value", 2],
            ["value", "target"],
            ["value", ["add", "x"]],
            ["value", ["abs", triple_abs]],
            ["value", ["mean", "x"]],
            ["value", ["fir", ["abs", "x"], [1]]],
            ["value", ["fir", "x", []]],
            ["value", ["fir", "x", [1] * 8]],
            ["value", ["fir", "x", [0, 0]]],
            ["value", ["fir", "x", [8.01]]],
            ["value", ["fir", "x", [True]]],
            ["value", ["fir", "x", [float("nan")]]],
            ["value", ["fir", "x", [float("inf")]]],
            ["value", ["fir", "x", ["1"]]],
            ["kernel", k, 25.0],
            ["kernel", k, 0],
            ["kernel", ["rbf", ["x", "x"], 1], 50],
            ["kernel", ["rbf", ["x", "y", "z", "x"], 1], 50],
            ["kernel", ["rbf", [], 1], 50],
            ["kernel", ["laplace", ["x"], 0.2499], 50],
            ["kernel", ["laplace", ["x"], 4.01], 50],
            ["kernel", ["sum", ["product", k, k], k], 50],
            ["ref", "missing"],
            ["ref", 1],
        ]
        for node in invalid_values:
            with self.subTest(node=node), self.assertRaises(ValueError):
                parse_program(document([node, ["value", "y"], ["value", "z"]]), "construction", LIBRARY, INPUTS)
        refs = [["ref", k] for k in LIBRARY]
        for proposal in (
            document(refs + [refs[0]]),
            document(refs[:2]),
            document([refs[0], refs[0], refs[1]]),
            document([refs[0], LIBRARY["level"], refs[2]]),
            document(refs).replace('"version": 2', '"version": 2.0'),
            document(refs).replace('"version": 2', '"version": true'),
            document(refs).replace('"version": 2', '"version": 1'),
            document(refs).replace('"version": 2', '"version": 2, "version": 2'),
            document(refs).replace('"version": 2', '"version": 2, "note": "x"'),
            "[]",
            "null",
            "```json\n" + document(refs),
        ):
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                parse_program(proposal, "construction", LIBRARY, INPUTS)
        for arm, library, names, proposal in (
            ("other", LIBRARY, INPUTS, refs),
            ("selection", LIBRARY, INPUTS, valid),
            ("selection", {"alias": ["ref", "level"], **LIBRARY}, INPUTS, refs),
            ("selection", LIBRARY, ["x", "y", "z", "z"], refs),
        ):
            with self.subTest(arm=arm, names=names), self.assertRaises(ValueError):
                parse_program(document(proposal), arm, library, names)

    def test_frames_masks_target_allowlist_and_state_validation(self):
        frame = panel().assign(target=17)
        mask = np.arange(len(frame)) < 6
        specs = list(LIBRARY.values())
        fit = fit_program(specs, frame, mask, input_names=INPUTS)
        np.testing.assert_array_equal(fit.transform(frame), fit.transform(frame.drop(columns="target")))
        with self.assertRaises(ValueError):
            fit_program([["value", "target"]], frame, mask, input_names=INPUTS)
        for bad in (mask[::-1].astype(int), mask[:3], ~np.ones_like(mask), pd.Series(mask), np.zeros((len(frame), 1))):
            with self.subTest(mask=repr(bad)), self.assertRaises(ValueError):
                fit_program(specs, frame, bad)
        for bad in (
            frame.iloc[::-1],
            frame[["x", "y", "z", "x"]],
            frame.assign(x=True),
            frame.assign(x=1 + 2j),
            frame.assign(x="1"),
            frame.assign(x=np.inf),
        ):
            with self.subTest(frame=repr(bad.dtypes)), self.assertRaises(ValueError):
                fit_program(specs, bad, mask)
        state = fit.to_dict()
        for field, idx, key, value in (
            ("coordinates", 0, "scale", 0),
            ("coordinates", 0, "signal", "y"),
            ("anchors", 2, "position", -1),
            ("anchors", 2, "values", [0]),
        ):
            changed = copy.deepcopy(state)
            changed[field][idx][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                FittedProgram.from_dict(changed)
