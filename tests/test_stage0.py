"""Stage 0 tests: the environment runs, demand is reproducible, and our classical
policies match the published gym-invmgmt numbers to the cent.

Run with:  pytest -q
"""

import numpy as np
import pytest

from invshift.envs import REGIMES, make_env, regime_mean_path

# M5 replays fixed real windows (no seed-driven demand); it has its own tests in test_stage8.py.
SEEDED_REGIMES = sorted(r for r in REGIMES if REGIMES[r].get("type") != "external")  # M5 sets are replayed, not seeded
from invshift.evaluate import PAPER_SEEDS, evaluate, run_episode
from invshift.policies import BaseStockPolicy, OraclePolicy, RandomPolicy, SSPolicy, ZeroPolicy

# Row "B_PaperReplication|serial|stationary|GW:False|BL:True" of the paper's
# results/benchmark_final_merged.csv (r2barati/gym-invmgmt-paper).  Std is population std (ddof=0).
PUBLISHED = {"oracle": (1023.94, 29.47), "base_stock": (776.86, 46.28), "sS": (872.94, 29.53)}


def test_env_shapes_and_episode_length():
    env = make_env("stationary")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,) and env.action_space.shape == (3,)
    k = run_episode(env, RandomPolicy(env), 0)
    assert env.unwrapped.period == 30 and np.isfinite(k["profit"])


@pytest.mark.parametrize("regime", SEEDED_REGIMES)
def test_same_seed_same_demand(regime):
    paths = []
    for _ in range(2):
        env = make_env(regime)
        run_episode(env, ZeroPolicy(env), 7)
        paths.append(env.unwrapped.D[:, 0].copy())
    assert np.allclose(paths[0], paths[1])
    env = make_env(regime)
    run_episode(env, ZeroPolicy(env), 8)
    assert not np.allclose(paths[0], env.unwrapped.D[:, 0])


def test_regime_mean_paths_are_what_we_say_they_are():
    assert np.allclose(regime_mean_path("stationary"), 20)
    assert regime_mean_path("trend")[-1] > 45  # 20 * (1 + 0.05*29) = 49
    assert regime_mean_path("shock")[14] == 20 and regime_mean_path("shock")[15] == 40
    assert len(regime_mean_path("long_horizon")) == 100


def test_heavy_tailed_has_fatter_tails_than_poisson():
    var = {}
    for regime in ("stationary", "heavy_tailed"):
        d = []
        for s in range(20):
            env = make_env(regime)
            run_episode(env, ZeroPolicy(env), s)
            d.append(env.unwrapped.D[:, 0])
        d = np.concatenate(d)
        var[regime] = d.var()
        assert abs(d.mean() - 20) < 1.5
    assert var["heavy_tailed"] > 2.5 * var["stationary"]


def test_classical_policies_match_paper_table():
    policies = {
        "base_stock": lambda env, s: BaseStockPolicy(env),
        "sS": lambda env, s: SSPolicy(env),
        "oracle": lambda env, s: OraclePolicy(env, s),
    }
    df = evaluate(policies, regimes=["stationary"], seeds=PAPER_SEEDS, verbose=False)
    for name, (mean, std) in PUBLISHED.items():
        p = df[df.policy == name]["profit"]
        assert abs(p.mean() - mean) < 0.01, name
        assert abs(p.std(ddof=0) - std) < 0.01, name


def test_oracle_is_an_upper_bound_on_every_regime():
    for regime in SEEDED_REGIMES:
        env = make_env(regime)
        env.reset(seed=42)
        bs = run_episode(env, SSPolicy(env), 42)["profit"]
        env = make_env(regime)
        oc = run_episode(env, OraclePolicy(env, 42), 42)["profit"]
        assert oc >= bs - 1e-6, regime
