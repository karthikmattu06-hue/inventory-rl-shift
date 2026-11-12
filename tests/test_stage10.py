"""Option B (train on M5 history, test on later M5 demand): the time split and the replay are what they claim."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from invshift.envs import DATA, M5Replay, m5_windows, make_env, split_regime

SPLIT = {"m5_pool.csv": 5000, "m5_val.csv": 10, "m5_future.csv": 50}


def day(col: pd.Series) -> pd.Series:
    """'d_1630' -> 1629 (0-based day index)."""
    return col.str[2:].astype(int) - 1


@pytest.mark.parametrize("name,n", SPLIT.items())
def test_files_shape(name, n):
    df = pd.read_csv(DATA / name)
    assert len(df) == n
    assert m5_windows(name[:-4].replace("_", "")).shape == (n, 60)


def test_time_split():
    pool, val, fut = (pd.read_csv(DATA / f) for f in SPLIT)
    for train in (pool, val):
        assert day(train.end_day).max() < 1500           # every training day before index 1500
    assert (day(fut.start_day) - 28).min() >= 1600         # test history starts at index 1600 or later
    assert not set(val.id) & set(pool.id)                  # validation series never in the pool
    assert fut.id.is_unique and val.id.is_unique
    assert pool.id.value_counts().max() <= 2


def test_scaling():
    for f in SPLIT:
        df = pd.read_csv(DATA / f)
        assert np.allclose(df.history_mean * df.scale, 20.0, rtol=1e-4)


def test_split_regime():
    assert split_regime("m5future:3") == ("m5future", 3)
    assert split_regime("m5:0") == ("m5", 0)
    assert split_regime("m5train") == ("m5train", None)
    assert split_regime("stationary") == ("stationary", None)


def test_future_window_replayed_exactly():
    env = make_env("m5future:7")
    env.reset(seed=0)
    for _ in range(60):
        env.step(np.zeros(3))
    assert np.allclose(env.unwrapped.D[:60].ravel(), m5_windows("m5future")[7])


def test_training_replay_draws_pool_windows_reproducibly():
    picks = []
    for _ in range(2):
        env = make_env("m5train")
        assert isinstance(env, M5Replay)
        env.reset(seed=123)
        ks = [env.last_window]
        for _ in range(3):
            env.reset()
            ks.append(env.last_window)
        picks.append(ks)
        for _ in range(60):
            env.step(np.zeros(3))
        assert np.allclose(env.unwrapped.D[:60].ravel(), m5_windows("m5pool")[ks[-1]])
    assert picks[0] == picks[1] and len(set(picks[0])) > 1
