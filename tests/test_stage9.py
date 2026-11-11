"""Tests for the lost-sales experiment: the capped base-stock heuristic and its tuned settings.

Run with:  pytest -q
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from invshift.envs import make_env
from invshift.evaluate import run_episode
from invshift.policies.capped import CappedBaseStockPolicy

ROOT = Path(__file__).resolve().parents[1]


def test_echelon_lead_times():
    env = make_env("stationary")
    env.reset(seed=0)
    assert CappedBaseStockPolicy(env).echelon_L == {1: 4, 2: 8, 3: 8}  # retailer, distributor, factory


def test_no_order_exceeds_the_cap():
    env = make_env("stationary", backlog=False, num_periods=60)
    obs, _ = env.reset(seed=3)
    pol = CappedBaseStockPolicy(env, level=2.0, cap=1.0)
    pol.reset(env)
    for t in range(60):
        mu, _ = pol.demand_stats(t)
        a = pol.act(obs, t)
        assert np.all(a <= 1.0 * mu + 1e-9)
        obs, *_ = env.step(a)


def test_no_cap_is_plain_echelon_base_stock():
    """With an infinite cap the policy must equal the same policy with a cap it never reaches."""
    profits = []
    for cap in (float("inf"), 1e9):
        env = make_env("stationary", backlog=False, num_periods=60)
        env.reset(seed=5)
        profits.append(run_episode(env, CappedBaseStockPolicy(env, level=1.4, cap=cap), 5)["profit"])
    assert profits[0] == pytest.approx(profits[1])


def test_tuned_settings_file():
    cfg = yaml.safe_load((ROOT / "configs" / "capped_basestock.yaml").read_text())
    assert cfg["level"] > 0 and (cfg["cap"] is None or cfg["cap"] > 0)
