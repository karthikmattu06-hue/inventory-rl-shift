"""Build the inventory environment for one named demand "regime".

Plain-language picture
----------------------
The simulator (gym-invmgmt, Serial-v0) is a 4-stage supply chain:

    raw material  ->  factory  ->  distributor  ->  retailer  ->  customers
      (node 4)       (node 3)       (node 2)         (node 1)      (node 0)

Every period (think: one day) the agent decides how much each stage orders
from the stage above it.  That is the 3-number action.  Goods take 4 periods
to travel on the two upstream links and arrive instantly on the raw-material
link.  Customers show up at the retailer with random demand (Poisson, mean 20
by default).  Unsold customers wait in a backlog and cost a penalty; unsold
stock costs a holding fee.  Reward each period = revenue - all costs.

A "regime" is one recipe for how customer demand behaves over the episode.
The whole project trains on the STATIONARY regime and tests on the others.

Observation (15 numbers for Serial-v0), in order:
    [0]      last period's customer demand
    [1]      current backlog at the retailer
    [2:5]    on-hand stock at retailer, distributor, factory
    [5:9]    units arriving at the retailer in 0,1,2,3 periods (pipeline)
    [9:13]   units arriving at the distributor in 0,1,2,3 periods
    [13]     period index t
    [14]     "sentiment" multiplier (always 1.0 here; goodwill is off)
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

import gym_invmgmt  # noqa: F401  (import registers "GymInvMgmt/Serial-v0")

ENV_ID = "GymInvMgmt/Serial-v0"
BASE_MU = 20.0  # mean customer demand per period in the base (stationary) regime


# --------------------------------------------------------------------------
# Regime catalogue
# --------------------------------------------------------------------------
# Each regime is a dict the simulator's DemandEngine understands, plus two
# optional keys of our own:
#   "num_periods": episode length (default 30)
#   "demand_dist": "poisson" (default) or "negbin" (heavy-tailed)
#
# The six regimes below are the experiment grid in the project plan.
REGIMES: dict[str, dict[str, Any]] = {
    # In-distribution control: what every policy is trained/tuned on.
    "stationary": {"type": "stationary"},
    # Demand grows 5% of the base level every period (mean 20 -> ~49 by t=29).
    "trend": {"type": "trend", "trend_slope": 0.05},
    # Demand swings +/-50% around the base on a 30-period sine wave.
    "seasonal": {"type": "seasonal", "seasonal_amp": 0.5},
    # Demand doubles permanently at period 15 (a sudden regime break).
    "shock": {"type": "shock", "shock_time": 15, "shock_mag": 2.0},
    # Same mean as stationary but fat tails: negative binomial, variance 5x Poisson.
    "heavy_tailed": {"type": "stationary", "demand_dist": "negbin", "negbin_dispersion": 5.0},
    # Stationary demand but a 100-period episode (tests long-horizon drift of the policy).
    "long_horizon": {"type": "stationary", "num_periods": 100},
    # Falling demand (added 2026-11-11, design review): mirrors of the two rising regimes.
    # decline: demand falls linearly from 20 to 5 over 60 periods (the reciprocal of the upward
    # trend's 3.95x at period 59).  drop: demand halves at period 15 (mirror of the x2 shock).
    "decline": {"type": "trend", "trend_slope": -0.75 / 59},
    "drop": {"type": "shock", "shock_time": 15, "shock_mag": 0.5},
    # Real demand: 50 Walmart M5 windows, chosen and scaled by scripts/build_m5_windows.py.
    # Not a demand recipe like the others; make_env("m5:<k>") replays window k.
    "m5": {"type": "external"},
    # The paper's hardest built-in combination, kept for cross-checks against Table 4.
    "trend_seasonal_shock": {"type": "combined_chaos", "effects": ["trend", "seasonal", "shock"]},
}


class NegativeBinomialDemand:
    """Heavy-tailed demand sampler the simulator can call like a distribution.

    The simulator calls ``dist(mu)`` and expects one number back.  A Poisson
    with mean mu has variance mu.  A negative binomial with mean mu and
    dispersion r has variance mu + mu^2 / r, so smaller r means fatter tails.
    With mu=20 and r=5 the variance is 100, five times the Poisson value.

    We draw from the DemandEngine's own random generator so that a given
    seed reproduces the same demand path, exactly as the built-in regimes do.
    """

    def __init__(self, engine, dispersion: float):
        self.engine = engine
        self.r = float(dispersion)

    def __call__(self, mu: float) -> float:
        mu = max(float(mu), 1e-6)
        p = self.r / (self.r + mu)  # numpy's success-probability parameterisation
        return float(self.engine.np_random.negative_binomial(self.r, p))


M5_WINDOWS = Path(__file__).resolve().parents[2] / "data" / "m5_windows.csv"


@lru_cache(maxsize=1)
def m5_windows() -> np.ndarray:
    """The 50 scaled M5 demand windows (rows) x 60 days (columns)."""
    if not M5_WINDOWS.exists():
        raise FileNotFoundError(f"{M5_WINDOWS} missing; run scripts/build_m5_windows.py first")
    with M5_WINDOWS.open() as f:
        rows = list(csv.DictReader(f))
    cols = sorted((c for c in rows[0] if c.startswith("d") and c[1:].isdigit()), key=lambda c: int(c[1:]))
    return np.array([[float(r[c]) for c in cols] for r in rows])


def split_regime(regime: str) -> tuple[str, int | None]:
    """"m5:7" -> ("m5", 7); any other name -> (name, None)."""
    if regime.startswith("m5:"):
        return "m5", int(regime.split(":", 1)[1])
    return regime, None


def regime_config(name: str) -> dict[str, Any]:
    """Return a copy of the DemandEngine config for a regime (our extra keys removed)."""
    if name not in REGIMES:
        raise KeyError(f"Unknown regime {name!r}. Choose from {sorted(REGIMES)}")
    cfg = dict(REGIMES[name])
    cfg.pop("num_periods", None)
    cfg.pop("demand_dist", None)
    cfg.pop("negbin_dispersion", None)
    cfg.setdefault("base_mu", BASE_MU)
    cfg.setdefault("use_goodwill", False)
    return cfg


def make_env(regime: str = "stationary", *, backlog: bool = True, num_periods: int | None = None) -> gym.Env:
    """Create a fresh Serial-v0 environment set to one demand regime.

    Args:
        regime: a key of ``REGIMES``.
        backlog: True = unmet demand waits (and is penalised); False = it is lost.
        num_periods: override episode length; default comes from the regime (30).

    Returns:
        A Gymnasium env.  Call ``env.reset(seed=s)`` before use; the seed fixes
        the demand path, so two policies evaluated with the same seed face the
        same customers.  That is what makes "% of oracle" a fair comparison.
    """
    base, window = split_regime(regime)
    if base == "m5":
        # Replay one real demand window exactly: no extra noise, the series is the demand.
        if window is None:
            raise KeyError('the M5 regime needs a window index: make_env("m5:<k>")')
        series = m5_windows()[window]
        T = len(series)
        if num_periods not in (None, T):
            raise ValueError(f"M5 windows are {T} periods long; got num_periods={num_periods}")
        demand_config = {"type": "stationary", "base_mu": float(series.mean()), "use_goodwill": False,
                         "external_series": series, "noise_scale": 0.0}
        return gym.make(ENV_ID, demand_config=demand_config, num_periods=T, backlog=backlog)
    if regime not in REGIMES:
        raise KeyError(f"Unknown regime {regime!r}. Choose from {sorted(REGIMES)}")
    spec = REGIMES[regime]
    T = num_periods or spec.get("num_periods", 30)
    env = gym.make(ENV_ID, demand_config=regime_config(regime), num_periods=T, backlog=backlog)

    if spec.get("demand_dist") == "negbin":
        core = env.unwrapped
        sampler = NegativeBinomialDemand(core.demand_engine, spec["negbin_dispersion"])
        # The retail edge (retailer -> customers) holds the demand distribution.
        for edge in core.network.retail_links:
            core.graph.edges[edge]["demand_dist"] = sampler
            core.graph.edges[edge]["dist_param"] = None
    return env


def regime_mean_path(regime: str, num_periods: int | None = None) -> np.ndarray:
    """Expected demand per period for a regime (useful for plots and sanity checks)."""
    env = make_env(regime, num_periods=num_periods)
    eng = env.unwrapped.demand_engine
    T = env.unwrapped.num_periods
    return np.array([eng.get_current_mu(t) for t in range(T)])


def load_regimes_yaml(path: str) -> dict[str, dict[str, Any]]:
    """Read a regimes file (same schema as ``REGIMES``) so experiments can be configured without code."""
    with open(path) as f:
        return yaml.safe_load(f)["regimes"]
