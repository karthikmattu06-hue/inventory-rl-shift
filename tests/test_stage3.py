"""Stage 3 tests: the hybrid starts as (s,S), the demand history holds the right
numbers, and the evaluation adapter feeds the network exactly what training did.

Run with:  pytest -q
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from invshift.envs import make_env
from invshift.evaluate import run_episode
from invshift.policies import SSPolicy
from invshift.wrappers import make_rl_env

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("regime", ["stationary", "shock", "long_horizon"])
def test_zero_correction_hybrid_is_exactly_sS(regime):
    """With the network's output at 0 the hybrid must earn what (s,S) earns, to the cent."""
    seed = 42
    raw = make_env(regime)
    raw.reset(seed=seed)
    sS_profit = run_episode(raw, SSPolicy(raw), seed)["profit"]

    env = make_rl_env(regime, residual_bound=5.0)
    env.reset(seed=seed)
    done, total = False, 0.0
    while not done:
        _, r, term, trunc, info = env.step(np.zeros(3))
        assert np.allclose(info["residual"], 0.0)
        total += r
        done = term or trunc
    assert total == pytest.approx(sS_profit, abs=1e-6)


def test_residual_is_bounded_and_clipped_at_zero():
    env = make_rl_env("stationary", residual_bound=5.0)
    env.reset(seed=1)
    for a in (np.ones(3), -np.ones(3), np.array([3.0, -3.0, 0.5])):
        _, _, _, _, info = env.step(a)
        assert np.all(np.abs(info["residual"]) <= 5.0 + 1e-9)
        assert np.all(info["base_order"] + info["residual"] >= 0)  # never a negative order


def test_observation_sizes():
    assert make_rl_env("stationary").observation_space.shape == (13,)
    assert make_rl_env("stationary", demand_history=5).observation_space.shape == (17,)
    assert make_rl_env("stationary", residual_bound=5).observation_space.shape == (16,)
    assert make_rl_env("stationary", residual_bound=5, residual_base_obs=False).observation_space.shape == (13,)


def test_demand_history_values():
    env = make_rl_env("stationary", demand_history=5)
    obs, _ = env.reset(seed=3)
    assert np.allclose(obs[13:], 0)  # nothing has happened yet
    core = env.unwrapped
    for _ in range(7):
        obs, *_ = env.step(np.zeros(3))
    t = core.period
    assert obs[0] == core.D[t - 1, 0]  # last period's demand, as before
    assert np.allclose(obs[13:], [core.D[t - j, 0] for j in range(2, 6)])  # the four before it


def test_hybrid_shows_the_order_it_will_correct():
    env = make_rl_env("stationary", residual_bound=5.0)
    obs, _ = env.reset(seed=5)
    for _ in range(6):
        shown = obs[13:16].copy()
        obs, _, _, _, info = env.step(np.zeros(3))
        assert np.allclose(info["base_order"], shown)


@pytest.mark.slow
@pytest.mark.parametrize("settings", [["residual_bound=5"], ["demand_history=5"], ["residual_bound=5", "demand_history=5"]])
def test_adapter_matches_training_pipeline(tmp_path, settings):
    """Train a few hundred steps, then drive the training env and the evaluation adapter
    side by side: identical network inputs every period, identical orders, identical profit."""
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--algo", "ppo", "--seed", "0", "--timesteps", "512",
           "--tag", "t3", "--out", str(tmp_path), "--quiet", "--set", "n_envs=2", "--set", "ppo.n_steps=64",
           "--set", "ppo.batch_size=32", "--set", "ppo.n_epochs=1", "--set", "eval_every=256",
           "--set", "tuning_seeds=[100]"]
    for s in settings:
        cmd += ["--set", s]
    subprocess.run(cmd, check=True, cwd=ROOT)

    from invshift.policies.rl import SB3Policy, env_kwargs
    from invshift.wrappers import combine

    pol = SB3Policy.from_run_dir(tmp_path / "ppo" / "t3" / "seed0")
    seed = 11
    train_env = make_rl_env("shock", **env_kwargs(pol.f))
    raw_env = make_env("shock")
    t_obs, _ = train_env.reset(seed=seed)
    r_obs, _ = raw_env.reset(seed=seed)
    pol.reset(raw_env)
    done, t, p_train, p_raw = False, 0, 0.0, 0.0
    while not done:
        x_eval, base = pol.network_input(r_obs, t)  # what evaluation feeds the network
        x_train = pol.vecnorm.normalize_obs(t_obs.astype(np.float32))  # what training fed it
        assert np.allclose(x_eval, x_train, atol=1e-5), f"inputs differ at t={t}"
        a, _ = pol.model.predict(x_train, deterministic=True)
        if pol.bound:
            order = combine(base, a, pol.bound, raw_env.unwrapped.action_space.high)
        else:
            order = (np.clip(np.asarray(a, dtype=np.float64), -1, 1) + 1) / 2 * pol.max_order
        t_obs, r1, term, trunc, _ = train_env.step(a)
        r_obs, r2, *_ = raw_env.step(order)
        p_train, p_raw = p_train + r1, p_raw + r2
        done, t = term or trunc, t + 1
    assert p_train == pytest.approx(p_raw, abs=1e-6)
