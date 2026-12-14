"""Paired circular moving-block intervals for pooled relative forecast MSE reduction."""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _daily_losses(frame: pd.DataFrame) -> tuple[np.ndarray, np.longdouble]:
    if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_complex_dtype(t) for t in frame.dtypes):
        raise ValueError("Squared losses must be real numeric values")
    values = frame.to_numpy(dtype=np.longdouble, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Squared losses must be finite and nonnegative in every date-industry cell")
    scale = values.max()
    if scale == 0:
        return np.zeros(len(frame), dtype=np.longdouble), scale
    return (values / scale).mean(axis=1), scale


def _block_sums(daily: np.ndarray, length: int) -> np.ndarray:
    """Sum the next `length` rows at every circular start without subtracting nearly equal prefix sums."""
    total = np.zeros_like(daily)
    segment = daily
    offset, width = 0, 1
    while width <= length:
        if length & width:
            total += np.roll(segment, -offset, axis=0)
            offset += width
        if 2 * width <= length:
            segment = segment + np.roll(segment, -width, axis=0)
        width *= 2
    return total


def _gain(candidate, comparator, candidate_scale, comparator_scale):
    # Split the scale ratio into mantissa and exponent so only the final loss ratio can overflow.
    cm, ce = np.frexp(candidate_scale)
    rm, re = np.frexp(comparator_scale)
    with np.errstate(over="ignore", under="ignore"):
        c, c_exp = np.frexp(candidate)
        r, r_exp = np.frexp(comparator)
        ratio = np.ldexp((c / r) * (cm / rm), c_exp - r_exp + ce - re)
        result = np.asarray(1 - ratio, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("The relative MSE reduction exceeds the finite floating-point range")
    return result


def paired_block_gain(
    candidate_losses: pd.DataFrame,
    comparator_losses: pd.DataFrame,
    block_lengths: Iterable[int],
    *,
    draws: int = 10_000,
    seed: int = 20261207,
) -> dict:
    """Estimate 1 − pooled candidate MSE / pooled comparator MSE and its 95% percentile intervals.

    Each draw resamples contiguous trading rows with replacement and keeps all industries together. Each block length
    uses its own seed stream. Any sampled zero comparator makes that length's unconditional interval undefined.
    """
    if not isinstance(candidate_losses, pd.DataFrame) or not isinstance(comparator_losses, pd.DataFrame):
        raise ValueError("Supply date-by-industry DataFrames of squared loss")
    if (
        candidate_losses.empty
        or not candidate_losses.index.equals(comparator_losses.index)
        or not candidate_losses.columns.equals(comparator_losses.columns)
    ):
        raise ValueError("Loss frames must be nonempty with identical trading dates and industry columns in order")
    for axis in (candidate_losses.index, candidate_losses.columns):
        if not axis.is_unique or not axis.is_monotonic_increasing or axis.hasnans:
            raise ValueError("Trading dates and industry columns must be sorted, unique and nonmissing")
    lengths = tuple(block_lengths)
    if not lengths or any(type(v) is bool or not isinstance(v, (int, np.integer)) or v < 1 for v in (draws, *lengths)):
        raise ValueError("Supply at least one positive integer block length and a positive integer draw count")
    if len(set(lengths)) != len(lengths) or type(seed) is bool or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Block lengths must be distinct and the seed must be a nonnegative integer")
    candidate, c_scale = _daily_losses(candidate_losses)
    comparator, r_scale = _daily_losses(comparator_losses)
    if r_scale == 0:
        raise ValueError("A zero pooled comparator MSE makes relative MSE reduction undefined")
    daily = np.column_stack((candidate, comparator))
    n, industries = candidate_losses.shape
    gain = float(_gain(candidate.sum(), comparator.sum(), c_scale, r_scale))
    intervals = []
    for requested in lengths:
        length = int(requested)
        if length >= n:
            # Truncating the first circular block to n dates gives one rotation of the entire panel.
            intervals.append({"block_length": length, "lower": gain, "upper": gain, "undefined_draws": 0})
            continue
        whole, tail = divmod(n, length)
        blocks_per_draw = whole + int(tail != 0)
        full_sums = _block_sums(daily, length)
        tail_sums = _block_sums(daily, tail) if tail else None
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), length]))
        replicate_gains = np.empty(draws, dtype=float)
        undefined = 0
        # Limit gathered blocks per chunk. Only date-level loss sums enter the bootstrap.
        chunk = max(1, 65_536 // blocks_per_draw)
        for first in range(0, draws, chunk):
            stop = min(first + chunk, draws)
            starts = rng.integers(n, size=(stop - first, blocks_per_draw))
            paired = full_sums[starts[:, :whole]].sum(axis=1)
            if tail_sums is not None:
                paired += tail_sums[starts[:, -1]]
            valid = paired[:, 1] > 0
            undefined += int((~valid).sum())
            sample_gains = replicate_gains[first:stop]
            sample_gains.fill(np.nan)
            sample_gains[valid] = _gain(paired[valid, 0], paired[valid, 1], c_scale, r_scale)
        lower, upper = (
            (None, None) if undefined else map(float, np.quantile(replicate_gains, [0.025, 0.975], method="linear"))
        )
        intervals.append({"block_length": length, "lower": lower, "upper": upper, "undefined_draws": undefined})
    return {
        "gain": gain,
        "n_dates": n,
        "n_industries": industries,
        "draws": int(draws),
        "seed": int(seed),
        "intervals": intervals,
    }
