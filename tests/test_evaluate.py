import numpy as np
import pytest

from predictive_maintenance.evaluate import bootstrap_ci, choose_threshold, evaluate


def test_threshold_separates_perfectly_separable_scores():
    y = np.array([0] * 50 + [1] * 10)
    p = np.array([0.1] * 50 + [0.9] * 10)
    t = choose_threshold(y, p)
    assert 0.1 < t <= 0.9
    assert evaluate(y, p, t)["f2"] == 1.0


def test_min_precision_constraint_raises_threshold():
    rng = np.random.default_rng(0)
    y = np.array([0] * 900 + [1] * 100)
    p = np.clip(np.where(y == 1, rng.normal(0.6, 0.2, 1000), rng.normal(0.3, 0.2, 1000)), 0, 1)
    free = choose_threshold(y, p, min_precision=0.0)
    constrained = choose_threshold(y, p, min_precision=0.5)
    assert constrained >= free


def test_unreachable_precision_falls_back_with_warning():
    y = np.array([0, 1] * 20)
    p = np.full(40, 0.5)
    with pytest.warns(UserWarning, match="No threshold reaches precision"):
        threshold = choose_threshold(y, p, min_precision=1.1)
    assert 0.05 <= threshold <= 0.95


def test_bootstrap_interval_contains_point_estimate_and_narrows():
    rng = np.random.default_rng(1)

    def sample(n):
        y = (rng.random(n) < 0.1).astype(int)
        p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, n), 0, 1)
        return y, p

    y_small, p_small = sample(300)
    y_large, p_large = sample(3000)
    small = bootstrap_ci(y_small, p_small, 0.4, n=200)["average_precision"]
    large = bootstrap_ci(y_large, p_large, 0.4, n=200)["average_precision"]
    assert small[0] <= evaluate(y_small, p_small, 0.4)["average_precision"] <= small[1]
    assert (large[1] - large[0]) < (small[1] - small[0])
