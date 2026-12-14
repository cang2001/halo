"""Verify independent-group splits and the training-only feedback used by the suite."""

import numpy as np
import pandas as pd

from competition.forecast_pilot.domain_data import DomainData, calendar_pair
from competition.forecast_pilot.suite_data import _grouped
from competition.forecast_pilot.suite_diagnostics import _folds, _summary
from competition.forecast_pilot.suite_static import SOURCES


def test_calendar_roundoff_and_signed_zero_have_one_encoding():
    phase = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    reference = np.array([[0.0, 1.0, 0.0, -1.0], [1.0, 0.0, -1.0, 0.0]])
    for values in (phase, np.nextafter(phase, np.inf), np.nextafter(phase, -np.inf)):
        assert np.array(calendar_pair(values)).tobytes() == reference.tobytes()


def test_building_geometry_holds_together_and_labels_are_sealed(tmp_path):
    path = tmp_path / "building.csv"
    headers = SOURCES["building"].headers
    rows = [
        [g + 1, 10 + g, 3, 4, 5, orientation, 0.2, 3, 100 + g, "unused"] for g in range(20) for orientation in (2, 4)
    ]
    source = pd.DataFrame(rows, columns=headers)
    source.to_csv(path, index=False)
    full = _grouped("building", path, True)
    for a in ("train", "valid", "test"):
        for b in ("train", "valid", "test"):
            if a != b:
                assert set(full.groups[full.split == a]).isdisjoint(full.groups[full.split == b])
    assert np.array_equal(full.features.orient4, source.X6 == 4)
    assert "Y1" not in full.features and "Y2" not in full.features
    source["Y1"] = source.Y1.astype(object)
    source.loc[full.split == "test", "Y1"] = "sealed-outcome"
    source.to_csv(path, index=False)
    dev = _grouped("building", path, False)
    pd.testing.assert_series_equal(dev.target, full.target[full.split != "test"])


def test_yacht_quarantines_every_speed_of_first_hull(tmp_path):
    path = tmp_path / "hulls.data"
    lines = [f"{h} 1 1 1 1 {s} {'sealed' if h == 0 else 3 + h}" for h in range(22) for s in (0.1, 0.2)]
    path.write_text("\n".join(lines))
    result = _grouped("yacht", path, True)
    assert len(result.target) == 42 and set(result.features.buoy) == set(range(1, 22))
    assert all(len(set(result.split[result.features.buoy == h])) == 1 for h in range(1, 22))


def test_residual_calibration_excludes_validation_and_future_groups():
    rng = np.random.default_rng(29)
    x = pd.DataFrame(rng.normal(size=(100, 2)), columns=["x", "z"])
    y = pd.Series(x.x**2 + 0.1 * x.z)
    groups = np.repeat(np.arange(25), 4)
    labels = np.array(["train"] * 80 + ["valid"] * 20)
    before = _summary("auto", DomainData(x, y, labels, groups))
    changed = x.copy()
    changed.loc[80:, "x"] = 1e11
    y.loc[80:] = -1e11
    assert _summary("auto", DomainData(changed, y, labels, groups)) == before
    assert before["out_of_fold_rows"] == 80
    assert before["strongest_shape_associations"][0]["library_shape"] == "square/x"
    for tr, va in _folds(groups, False):
        assert set(groups[tr]).isdisjoint(groups[va])
    for tr, va in _folds(groups, True):
        assert max(tr) < min(va)
