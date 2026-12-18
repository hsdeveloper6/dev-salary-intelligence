"""Conformal prediction ranges (intervals.py)."""
import numpy as np

from salary_intel.intervals import build_intervals, conformal_quantile, split_validation


def test_conformal_cutoff_is_the_right_order_statistic():
    # 9 scores, 90%: ceil((9 + 1) * 0.9) = 9 -> the 9th smallest (the largest)
    scores = np.array([5, 1, 9, 3, 7, 2, 8, 4, 6], float)
    assert conformal_quantile(scores, 0.9) == 9
    # 99 scores 1..99, 80%: ceil(100 * 0.8) = 80 -> 80
    assert conformal_quantile(np.arange(1, 100, dtype=float), 0.8) == 80


def test_cqr_covers_at_least_the_level_on_calibration():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    lo, hi = np.full_like(y, -1.0), np.full_like(y, 1.0)   # deliberately too narrow (~68%)
    p = np.zeros_like(y)
    iv, cuts = build_intervals(90, lo, hi, p, y, lo, hi, p)
    low, high = iv["cqr"]
    assert np.mean((y >= low) & (y <= high)) >= 0.90
    assert cuts["cqr"] > 0                                  # it had to widen


def test_low_never_above_high_even_if_quantiles_cross():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 500)
    lo, hi = np.full_like(y, 0.5), np.full_like(y, -0.5)   # crossed on purpose
    p = np.zeros_like(y)
    iv, _ = build_intervals(90, lo, hi, p, y, lo, hi, p)
    for low, high in iv.values():
        assert np.all(low <= high)


def test_validation_split_halves_are_disjoint_and_complete():
    stop, cal = split_validation(1001)
    assert len(set(stop) & set(cal)) == 0
    assert sorted(np.concatenate([stop, cal]).tolist()) == list(range(1001))
    again_stop, _ = split_validation(1001)
    assert np.array_equal(stop, again_stop)                 # seeded: same split every time
