"""Debugging ladder, rung 1 and rung 2 plumbing (design review 2026-11-16).

check_env: Gymnasium's own interface checker passes on every training environment.
newsvendor: the known-answer problem used in scripts/ladder.py has the optimum we claim.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from invshift.wrappers import make_rl_env

ROOT = Path(__file__).resolve().parents[1]

TRAINING_ENVS = {
    "plain": dict(regime="stationary", num_periods=60),
    "hybrid": dict(regime="stationary", num_periods=60, residual_bound=10),
    "history": dict(regime="stationary", num_periods=60, demand_history=5),
    "randomised": dict(regime="stationary", num_periods=60, demand_randomization="half", demand_history=5),
    "lost_sales": dict(regime="stationary", backlog=False, num_periods=60),
    "m5train": dict(regime="m5train"),
    "m5train2": dict(regime="m5train2", demand_history=5),
}


@pytest.mark.parametrize("name", TRAINING_ENVS)
def test_check_env_passes(name):
    kw = dict(TRAINING_ENVS[name])
    env = make_rl_env(kw.pop("regime"), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # infinite observation bounds (demand history) are expected
        # skip_close_check: that check rebuilds the env from its registry spec, which cannot replay
        # our wrappers; it only tests that close() can be called twice.
        check_env(env, skip_render_check=True, skip_close_check=True)


def _ladder():
    spec = importlib.util.spec_from_file_location("ladder", ROOT / "scripts" / "ladder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_newsvendor_known_optimum():
    L = _ladder()
    assert L.Q_STAR == 24  # Poisson(20): P(D <= 23) = 0.787 < 0.8 <= P(D <= 24) = 0.843
    costs = {q: L.expected_cost(q) for q in range(15, 35)}
    assert min(costs, key=costs.get) == L.Q_STAR  # the critical-fractile answer is the true minimiser
    assert L.expected_cost(20) > 1.3 * L.expected_cost(24)  # "order the mean" is clearly worse
    env = L.newsvendor_env()
    assert np.isclose(env.action(np.array([-0.52]))[0], 24.0)  # our ScaleAction maps -0.52 to 24 units
    _, r, term, trunc, _ = env.step(np.array([-0.52]))  # one step, really terminated
    assert term and not trunc and r <= 0
