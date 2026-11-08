"""Tests for invshift.stats: the bootstrap behaves sensibly, pairing does what it
claims, and point estimates agree with the rliable library (Agarwal et al. 2021).

rliable is only needed for the cross-check; those tests are skipped if it is
not installed (``pip install rliable``).
"""

import numpy as np
import pandas as pd
import pytest

from invshift.stats import drop, interval, iqm, paired_difference, prob_improvement, score_matrix

rng = np.random.default_rng(0)


def test_interval_contains_point_and_shrinks_with_more_data():
    small = rng.normal(80, 5, size=(5, 10))
    big = rng.normal(80, 5, size=(5, 200))
    a, b = interval(small, reps=2000), interval(big, reps=2000)
    assert a.lo <= a.value <= a.hi
    assert (b.hi - b.lo) < (a.hi - a.lo)


def test_classical_policy_is_a_single_run():
    m = rng.normal(85, 3, size=(1, 10))
    est = interval(m, reps=2000)
    assert est.lo < est.value < est.hi  # path luck alone still gives a non-zero interval


def test_pairing_cancels_shared_path_difficulty():
    """Two policies that differ by exactly 2 points on every path: the paired
    difference is exactly 2 with a zero-width interval, although each policy
    alone has a wide interval (paths vary a lot)."""
    paths = rng.normal(70, 15, size=10)
    a = (paths + 2.0)[None, :]
    b = paths[None, :]
    diff, poi = paired_difference(a, b, reps=2000)
    assert diff.value == pytest.approx(2.0) and diff.lo == pytest.approx(2.0) and diff.hi == pytest.approx(2.0)
    assert poi.value == 1.0
    assert interval(b, reps=2000).hi - interval(b, reps=2000).lo > 5


def test_drop_is_negative_when_the_shift_hurts():
    base = rng.normal(85, 2, size=(5, 10))
    shifted = base - 30 + rng.normal(0, 2, size=(5, 10))
    d = drop(shifted, base, reps=2000)
    assert d.hi < 0 and d.value == pytest.approx(-30, abs=2)


def test_score_matrix_layout():
    rows = [{"policy": "p", "regime": "r", "train_seed": s, "eval_seed": e, "pct_of_oracle": 10 * s + e}
            for s in (1, 0) for e in (5, 3)]
    rows += [{"policy": "c", "regime": "r", "train_seed": pd.NA, "eval_seed": e, "pct_of_oracle": e} for e in (5, 3)]
    df = pd.DataFrame(rows)
    assert score_matrix(df, "p", "r").tolist() == [[3, 5], [13, 15]]  # rows by train seed, columns by eval seed
    assert score_matrix(df, "c", "r").tolist() == [[3, 5]]


try:  # only the cross-checks need rliable; the tests above always run
    import rliable.metrics as rliable_metrics
except ImportError:
    rliable_metrics = None
needs_rliable = pytest.mark.skipif(rliable_metrics is None, reason="rliable not installed")


@needs_rliable
def test_iqm_matches_rliable():
    m = rng.normal(80, 10, size=(5, 10))
    assert iqm(m) == pytest.approx(rliable_metrics.aggregate_iqm(m))


@needs_rliable
@pytest.mark.parametrize("ties", [False, True])
def test_probability_of_improvement_matches_rliable(ties):
    """rliable takes (runs x tasks); with demand paths as its tasks the two definitions coincide."""
    x = rng.normal(80, 5, size=(5, 10))
    y = rng.normal(78, 5, size=(5, 10))
    if ties:
        x, y = np.round(x), np.round(y)
    assert prob_improvement(x, y) == pytest.approx(rliable_metrics.probability_of_improvement(x, y))
    c = rng.normal(79, 5, size=(1, 10))  # a classical rule: one "run"
    assert prob_improvement(x, c) == pytest.approx(rliable_metrics.probability_of_improvement(x, c))
