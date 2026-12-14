"""Compare paired circular block intervals with direct date-by-date resampling."""

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot.headroom_uncertainty import paired_block_gain


def _frame(values):
    data = np.asarray(values, dtype=float)
    return pd.DataFrame(
        data, index=pd.bdate_range("2020-12-28", periods=len(data)), columns=list("ABC")[: data.shape[1]]
    )


def _brute(candidate, comparator, length, draws, seed):
    n = len(candidate)
    rng = np.random.default_rng(np.random.SeedSequence([seed, length]))
    values = []
    for _ in range(draws):
        starts = rng.integers(n, size=(n + length - 1) // length)
        dates = np.concatenate([(a + np.arange(length)) % n for a in starts])[:n]
        base = comparator[dates].mean()
        values.append(1 - candidate[dates].mean() / base if base else np.nan)
    return np.array(values)


def test_full_panel_and_truncated_tail_match_brute_force_and_ratio_of_pooled_mses():
    candidate = _frame([[8, 3], [6, 4], [2, 9], [2, 1], [25, 7], [1, 1], [9, 6]])
    comparator = _frame([[20, 1], [18, 5], [9, 3], [2, 1], [7, 1], [3, 4], [12, 2]])
    draws, seed = 1009, 173
    result = paired_block_gain(candidate, comparator, [1, 2, 4], draws=draws, seed=seed)
    c, r = candidate.to_numpy(), comparator.to_numpy()
    assert result["gain"] == pytest.approx(1 - c.mean() / r.mean())
    assert result["gain"] != pytest.approx(np.mean(1 - c.mean(axis=0) / r.mean(axis=0)))
    assert (result["n_dates"], result["n_industries"]) == c.shape
    for interval in result["intervals"]:
        expected = _brute(c, r, interval["block_length"], draws, seed)
        np.testing.assert_allclose(
            [interval["lower"], interval["upper"]], np.quantile(expected, [0.025, 0.975]), rtol=1e-13, atol=1e-15
        )
        assert interval["undefined_draws"] == 0


def test_joint_date_draws_keep_paired_forecasters_and_correlated_industries_together():
    market_move = np.array([1, 95, 3, 10, 4, 64, 8, 13, 1], dtype=float)
    base = _frame(np.column_stack((market_move, market_move * 7)))
    # Gains differ by industry, but their sum on each date always equals one quarter of the original loss.
    alternate = _frame(np.column_stack((market_move * 2.25, market_move * 3.75)))
    for candidate, gain in [(base, 0.0), (alternate, 0.25), (base * 0, 1.0), (base * 1.25, -0.25)]:
        result = paired_block_gain(candidate, base, [1, 3, 4, len(base), 20], draws=857, seed=4)
        assert result["gain"] == pytest.approx(gain)
        for interval in result["intervals"]:
            np.testing.assert_allclose([interval["lower"], interval["upper"]], gain, atol=1e-15)


def test_seed_streams_are_stable_by_block_length_and_across_chunks():
    # This forces multiple fixed-memory chunks at block length 1.
    base = _frame([[i + 1, i % 7 + 1] for i in range(37)])
    candidate = _frame([[i % 9 + 1, i % 3 + 1] for i in range(37)])
    both = paired_block_gain(candidate, base, [5, 1], draws=2500, seed=32)
    single = paired_block_gain(candidate, base, [1], draws=2500, seed=32)
    assert both["intervals"][1] == single["intervals"][0]
    brute = _brute(candidate.to_numpy(), base.to_numpy(), 1, 2500, 32)
    np.testing.assert_allclose(
        [single["intervals"][0]["lower"], single["intervals"][0]["upper"]], np.quantile(brute, [0.025, 0.975])
    )


def test_zero_comparator_is_explicit_at_the_point_and_in_replicates():
    base, candidate = _frame([[1], [0]]), _frame([[2], [1]])
    with pytest.raises(ValueError, match="zero pooled comparator"):
        paired_block_gain(candidate, base * 0, [1])
    result = paired_block_gain(candidate, base, [1, 2], draws=600, seed=28)
    invalid = np.isnan(_brute(candidate.to_numpy(), base.to_numpy(), 1, 600, 28)).sum()
    assert invalid > 0
    assert result["intervals"][0] == {"block_length": 1, "lower": None, "upper": None, "undefined_draws": invalid}
    assert result["intervals"][1]["lower"] == result["intervals"][1]["upper"] == result["gain"]


def test_finite_extreme_scale_avoids_aggregate_overflow():
    base = _frame([[1e308, 1e308], [5e307, 8e307], [1e308, 3e307]])
    result = paired_block_gain(base * 0.5, base, [1, 2], draws=100)
    assert result["gain"] == pytest.approx(0.5)
    assert result["intervals"][0]["lower"] == pytest.approx(0.5)


def test_reject_misalignment_unsorted_axes_duplicate_cells_and_invalid_values():
    frame = _frame([[1, 2], [2, 1]])
    for other in [frame.iloc[::-1], frame.iloc[:, ::-1], frame.rename(columns={"B": "C"}), frame.iloc[:1]]:
        with pytest.raises(ValueError, match="identical"):
            paired_block_gain(frame, other, [1])
    for invalid in [
        frame.iloc[::-1],
        frame.iloc[:, ::-1],
        frame.rename(columns={"B": "A"}),
        frame.set_axis([1, 1], axis=0),
    ]:
        with pytest.raises(ValueError, match="sorted, unique"):
            paired_block_gain(invalid, invalid, [1])
    for value in (np.nan, np.inf, -1):
        bad = frame.copy()
        bad.iloc[0, 0] = value
        with pytest.raises(ValueError, match="finite and nonnegative"):
            paired_block_gain(bad, frame, [1])
    for lengths in ([], [1, 1], [0], [1.5], [True]):
        with pytest.raises(ValueError):
            paired_block_gain(frame, frame, lengths)
