"""Tests for the regimes added after the design review (2026-11-11): falling demand and M5.

Run with:  pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from invshift.envs import M5_WINDOWS, m5_windows, make_env, regime_mean_path
from invshift.evaluate import run_episode
from invshift.policies import OraclePolicy, SSPolicy

needs_m5 = pytest.mark.skipif(not M5_WINDOWS.exists(), reason="data/m5_windows.csv not built")


def test_decline_and_drop_are_the_mirrors():
    d = regime_mean_path("decline", 60)
    assert d[0] == pytest.approx(20) and d[59] == pytest.approx(5)  # 20 -> 5 (reciprocal of the trend's 3.95x)
    assert np.all(np.diff(d) < 0)
    dr = regime_mean_path("drop", 60)
    assert dr[14] == 20 and dr[15] == 10 and dr[59] == 10


@needs_m5
def test_m5_windows_follow_the_protocol():
    w = pd.read_csv(M5_WINDOWS)
    assert len(w) == 50 and w["id"].is_unique  # 50 windows, at most one per series
    assert (w["history_mean"] >= 8).all()
    assert m5_windows().shape == (50, 60)
    assert np.all(m5_windows() >= 0)


@needs_m5
@pytest.mark.parametrize("k", [0, 17, 49])
def test_m5_replay_is_exact_and_seed_free(k):
    series = m5_windows()[k]
    paths = []
    for seed in (1, 2):
        env = make_env(f"m5:{k}")
        env.reset(seed=seed)
        run_episode(env, SSPolicy(env), seed)
        paths.append(env.unwrapped.D[:60, 0].copy())
    assert np.allclose(paths[0], series) and np.allclose(paths[1], series)


@needs_m5
@pytest.mark.parametrize("k", [0, 1, 25])
def test_oracle_is_an_upper_bound_on_m5(k):
    env = make_env(f"m5:{k}")
    env.reset(seed=0)
    ceiling = run_episode(env, OraclePolicy(env, 0), 0)["profit"]
    env = make_env(f"m5:{k}")
    env.reset(seed=0)
    assert run_episode(env, SSPolicy(env), 0)["profit"] <= ceiling + 1e-6


def test_m5_needs_a_window_index():
    with pytest.raises(KeyError):
        make_env("m5")
