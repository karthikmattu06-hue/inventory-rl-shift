"""Stage 4 tests: demand randomisation draws what it says it draws, the simulator
really uses those draws, and no test-strength setting can appear in "half" mode.

Run with:  pytest -q
"""

import numpy as np
import pytest

from invshift.envs import make_env, regime_mean_path
from invshift.wrappers import (
    DR_MODES,
    TEST_SEASONAL_AMP,
    TEST_SHOCK_MAG,
    TEST_TREND_SLOPE,
    DemandRandomization,
    make_rl_env,
)


def _wrapper(env) -> DemandRandomization:
    while not isinstance(env, DemandRandomization):
        env = env.env
    return env


def test_half_mode_stays_inside_half_strength_and_never_reaches_test_settings():
    env = make_rl_env("stationary", demand_randomization="half")
    dr = _wrapper(env)
    env.reset(seed=0)
    seen = {"trend": 0, "seasonal": 0, "shock": 0, "none": 0}
    for _ in range(400):
        env.reset()
        s = dr.last_sample
        assert abs(s["trend_slope"]) <= TEST_TREND_SLOPE / 2 < TEST_TREND_SLOPE
        assert 0 <= s["seasonal_amp"] <= TEST_SEASONAL_AMP / 2 < TEST_SEASONAL_AMP
        assert 0.5 <= s["shock_mag"] <= 1.5 < TEST_SHOCK_MAG
        assert 5 <= s["shock_time"] <= 25
        for e in s["effects"]:
            seen[e] += 1
        seen["none"] += not s["effects"]
    assert all(v > 20 for v in seen.values())  # every effect, and plain stationary, show up in training


def test_simulator_uses_the_sampled_pattern():
    """The demand mean the engine reports must follow the drawn parameters."""
    env = make_rl_env("stationary", demand_randomization="half")
    dr = _wrapper(env)
    env.reset(seed=1)
    for _ in range(30):
        env.reset()
        s, eng = dr.last_sample, env.unwrapped.demand_engine
        t = 20
        mu = 20.0
        if "trend" in s["effects"]:
            mu *= 1 + s["trend_slope"] * t
        if "seasonal" in s["effects"]:
            mu *= 1 + s["seasonal_amp"] * np.sin(eng.seasonal_freq * t)
        if "shock" in s["effects"] and t >= s["shock_time"]:
            mu *= s["shock_mag"]
        assert eng.get_current_mu(t) == pytest.approx(mu)


def test_same_seed_same_training_demand():
    draws = []
    for _ in range(2):
        env = make_rl_env("stationary", demand_randomization="half")
        dr = _wrapper(env)
        env.reset(seed=7)
        seq = []
        for _ in range(5):
            env.reset()
            seq.append((tuple(dr.last_sample["effects"]), dr.last_sample["trend_slope"]))
        draws.append(seq)
    assert draws[0] == draws[1]


def test_matched_mode_is_the_test_settings():
    r = DR_MODES["matched"]
    assert r["trend_slope"] == (0.05, 0.05) and r["seasonal_amp"] == (0.5, 0.5)
    assert r["shock_mag"] == (2.0, 2.0) and r["shock_time"] == (15, 15)


def test_evaluation_regimes_are_untouched():
    """Creating and resetting a randomised training env must not change the test regimes."""
    env = make_rl_env("stationary", demand_randomization="half")
    for _ in range(10):
        env.reset()
    assert np.allclose(regime_mean_path("stationary"), 20)
    assert regime_mean_path("trend")[-1] == pytest.approx(20 * (1 + 0.05 * 29))
    assert regime_mean_path("shock")[15] == 40
    assert make_env("trend").unwrapped.demand_engine.trend_slope == 0.05


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make_rl_env("stationary", demand_randomization="full")


def test_training_episode_length_can_be_set():
    """Stage 6: train_periods=60 gives 60-period training episodes; the default stays 30."""
    for periods, expected in ((None, 30), (60, 60)):
        env = make_rl_env("stationary", num_periods=periods, demand_randomization="half")
        env.reset(seed=0)
        steps, done = 0, False
        while not done:
            _, _, term, trunc, _ = env.step(np.zeros(3))
            steps, done = steps + 1, term or trunc
        assert steps == expected
