"""Hand-checkable tests for training subsets and range-based extrapolation splits."""

from unittest import TestCase, main

import numpy as np
import pandas as pd

from competition.forecast_pilot import regime_study as rs
from competition.forecast_pilot.domain_data import DomainData


def _data():
    values = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    frame = pd.DataFrame({"axis": values, "other": np.arange(10.0)})
    split = np.array(["train"] * 6 + ["valid"] * 2 + ["test"] * 2)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    return DomainData(frame, pd.Series(np.arange(10.0)), split, groups)


class RegimeTests(TestCase):
    def test_range_split_assigns_by_axis_and_keeps_ties_together(self):
        data = _data()
        # Shuffle the rows: the assignment must depend only on axis values.
        order = np.array([9, 3, 0, 7, 2, 5, 1, 8, 4, 6])
        shuffled = DomainData(
            data.features.iloc[order], data.target.iloc[order], data.split[order], data.groups[order]
        )
        out = rs.range_split(shuffled, "axis")
        by_value = dict(zip(shuffled.features.axis, out.split, strict=True))
        # Six of ten rows are at or below 5; the 80% boundary is the eighth value, 7.
        self.assertEqual([by_value[v] for v in (1, 2, 3, 4, 5)], ["train"] * 5)
        self.assertEqual([by_value[v] for v in (6, 7)], ["valid"] * 2)
        self.assertEqual([by_value[v] for v in (8, 9)], ["test"] * 2)
        np.testing.assert_array_equal(out.groups, shuffled.groups)

    def test_range_split_refuses_an_axis_that_empties_test(self):
        data = _data()
        frame = data.features.assign(axis=[1.0] * 2 + [2.0] * 8)
        with self.assertRaisesRegex(ValueError, "empty partition"):
            rs.range_split(DomainData(frame, data.target, data.split, data.groups), "axis")

    def test_subsample_keeps_whole_groups_and_all_evaluation_rows(self):
        data = _data()
        out = rs.subsample_training(data, 0.1, 3)
        train_groups = set(np.asarray(out.groups)[np.asarray(out.split) == "train"])
        # At least two of the three training groups survive, each with all its rows.
        self.assertEqual(len(train_groups), 2)
        self.assertEqual(int((np.asarray(out.split) == "train").sum()), 4)
        self.assertEqual(int((np.asarray(out.split) != "train").sum()), 4)
        self.assertEqual(rs.subsample_training(data, 0.1, 3).groups.tolist(), out.groups.tolist())

    def test_axes_cover_exactly_the_grouped_tasks(self):
        self.assertEqual(set(rs.RANGE_AXES), set(rs.GROUPED))


if __name__ == "__main__":
    main()
