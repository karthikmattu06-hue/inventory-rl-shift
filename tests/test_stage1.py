"""Stage 1 tests: the RL wrappers change nothing about the economics, the saved-agent
adapter reproduces the training-time transformations, and a tiny PPO run goes
end to end (train -> save -> load -> evaluate).

Run with:  pytest -q
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from invshift.envs import make_env
from invshift.evaluate import evaluate, run_episode
from invshift.policies import ConstantPolicy, SSPolicy
from invshift.policies.base import Policy
from invshift.wrappers import MAX_ORDER, make_rl_env, trim_observation

ROOT = Path(__file__).resolve().parents[1]


def test_rl_env_spaces():
    env = make_rl_env("stationary")
    assert env.action_space.shape == (3,) and env.action_space.low.min() == -1 and env.action_space.high.max() == 1
    assert env.observation_space.shape == (13,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (13,)


def test_action_scaling_endpoints():
    env = make_rl_env("stationary", max_order=100)
    scale = env.env  # the ScaleAction layer under TrimObservation
    assert np.allclose(scale.action(np.array([-1.0, 0.0, 1.0])), [0.0, 50.0, 100.0])
    assert np.allclose(scale.action(np.array([-3.0, 3.0, 0.0])), [0.0, 100.0, 50.0])  # out-of-range is clipped


def test_trim_matches_wrapper():
    raw = make_env("stationary")
    wrapped = make_rl_env("stationary")
    o_raw, _ = raw.reset(seed=3)
    o_wr, _ = wrapped.reset(seed=3)
    assert np.allclose(trim_observation(o_raw), o_wr)
    assert np.allclose(o_raw[:13], o_wr)


class _ThroughWrapper(Policy):
    """Run a units-based policy through the [-1, 1] interface: units -> [-1, 1] -> units."""

    name = "sS_via_wrapper"

    def __init__(self, inner: Policy, max_order: float):
        self.inner, self.max_order = inner, max_order

    def reset(self, env):
        self.inner.reset(env)

    def act(self, obs, t):
        units = np.asarray(self.inner.act(obs, t), dtype=np.float64)
        return 2.0 * np.clip(units, 0, self.max_order) / self.max_order - 1.0


@pytest.mark.parametrize("regime", ["stationary", "shock"])
def test_wrappers_do_not_change_profit(regime):
    """(s,S) orders never exceed 100 here, so round-tripping through the wrapper is lossless."""
    seed = 42
    raw = make_env(regime)
    raw.reset(seed=seed)
    direct = run_episode(raw, SSPolicy(raw), seed)["profit"]

    wrapped = make_rl_env(regime, max_order=MAX_ORDER)
    wrapped.reset(seed=seed)
    inner = SSPolicy(wrapped)  # reads env.unwrapped, so it sees the same simulator
    via = run_episode(wrapped, _ThroughWrapper(inner, MAX_ORDER), seed)["profit"]
    assert abs(direct - via) < 1e-6


def test_constant_policy_is_the_learned_nothing_floor():
    df = evaluate({"const20": lambda env, seed: ConstantPolicy(env, 20.0)}, regimes=["stationary"], seeds=[42], verbose=False)
    assert 70 < df["pct_of_oracle"].iloc[0] < 80  # ~74% on seed 42


def test_fixed_scale_observation():
    plain = make_rl_env("stationary")
    scaled = make_rl_env("stationary", obs_scale=100)
    o1, _ = plain.reset(seed=4)
    o2, _ = scaled.reset(seed=4)
    assert np.allclose(o1 / 100, o2)


@pytest.mark.slow
@pytest.mark.parametrize("obs_norm", ["running", "fixed"])
def test_tiny_ppo_run_end_to_end(tmp_path, obs_norm):
    """A few hundred steps of PPO: proves train.py, saving, loading and evaluation agree,
    for both observation pipelines; and that the adapter reproduces the training-time input."""
    cmd = [
        sys.executable, str(ROOT / "scripts" / "train.py"),
        "--algo", "ppo", "--seed", "0", "--timesteps", "512", "--tag", "test", "--out", str(tmp_path), "--quiet",
        "--set", "n_envs=2", "--set", "ppo.n_steps=64", "--set", "ppo.batch_size=32", "--set", "ppo.n_epochs=1",
        "--set", "eval_every=256", "--set", "tuning_seeds=[100,101]", "--set", f"obs_norm={obs_norm}",
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    run_dir = tmp_path / "ppo" / "test" / "seed0"
    assert (run_dir / "model.zip").exists() and (run_dir / "vecnormalize.pkl").exists()

    from invshift.policies.rl import SB3Policy, load_rl_policy

    df = evaluate({"ppo": load_rl_policy(run_dir)}, regimes=["stationary", "long_horizon"], seeds=[42], verbose=False)
    assert np.isfinite(df["pct_of_oracle"]).all()
    assert (df["regime"] == "long_horizon").any()  # the 100-period regime works with the trimmed observation

    # The adapter on a raw observation must equal what training fed the network.
    pol = SB3Policy.from_run_dir(run_dir)
    raw_obs, _ = make_env("stationary").reset(seed=9)
    train_obs, _ = make_rl_env("stationary", obs_scale=pol.obs_scale).reset(seed=9)
    expected = pol.vecnorm.normalize_obs(train_obs.astype(np.float32))
    x = trim_observation(raw_obs.astype(np.float32))
    x = x / pol.obs_scale if pol.obs_scale else x
    assert np.allclose(pol.vecnorm.normalize_obs(x), expected)
    assert (pol.obs_scale is None) == (obs_norm == "running")

    # "No clipping" evaluation only lifts the limit.
    assert SB3Policy.from_run_dir(run_dir, clip_obs=float("inf")).vecnorm.clip_obs == float("inf")
