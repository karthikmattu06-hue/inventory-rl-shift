"""Run policies across demand regimes and seeds; report profit and % of oracle.

The central idea: every (regime, seed) pair fixes one demand path.  We run the
oracle once on that path to get the ceiling, then score each policy on the
same path as  100 * profit / oracle_profit.  Because the customers are
identical, any difference is the policy's doing, not luck.

Usage from code::

    from invshift.evaluate import evaluate
    df = evaluate({"base_stock": lambda env, seed: BaseStockPolicy(env)},
                  regimes=["stationary", "shock"], seeds=range(10))

``evaluate`` returns one row per (policy, regime, seed) with profit, fill rate,
average stock, backlog and the oracle-normalised score.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from functools import lru_cache

import numpy as np
import pandas as pd

from invshift.envs import make_env
from invshift.policies.base import Policy
from invshift.policies.oracle import OraclePolicy

PolicyFactory = Callable[[object, int], Policy]  # (env, seed) -> Policy

# The paper's evaluation seeds; reusing them lets us check our numbers against Table 4.
PAPER_SEEDS = [42, 123, 456, 789, 1011, 2022, 3033, 4044, 5055, 6066]


def run_episode(env, policy: Policy, seed: int, record: bool = False) -> dict:
    """Play one episode and return its KPIs (and the per-period trace if ``record``)."""
    obs, _ = env.reset(seed=seed)
    policy.reset(env)
    core, done, t = env.unwrapped, False, 0
    while not done:
        obs, _, term, trunc, _ = env.step(policy.act(obs, t))
        done, t = term or trunc, t + 1
    T = core.period
    demand_total = float(core.D[:T].sum())
    sold = sum(float(core.S[:T, core.network.network_map[e]].sum()) for e in core.network.retail_links)
    main_idx = [core.network.node_map[n] for n in core.network.main_nodes]
    out = {
        "profit": float(core.P[:T].sum()),
        "fill_rate": min(1.0, sold / demand_total) if demand_total > 0 else 1.0,  # share of demand served
        "avg_inventory": float(core.X[1 : T + 1, main_idx].mean()),
        "total_backlog": float(core.U[:T].sum()),
        "order_std": float(core.action_log[:T].std()),  # how jumpy the orders were (bullwhip proxy)
    }
    if record:
        out["trace"] = {
            "demand": core.D[:T, 0].copy(),
            "retail_inventory": core.X[1 : T + 1, core.network.node_map[core.network.retail[0]]].copy(),
            "backlog": core.U[:T, 0].copy(),
            "orders": core.action_log[:T].copy(),
            "profit": core.P[:T].sum(axis=1),
        }
    return out


@lru_cache(maxsize=None)
def oracle_profit(regime: str, seed: int, backlog: bool = True, num_periods: int | None = None) -> float:
    """Cached ceiling for one demand path (the LP solve is the slow part)."""
    env = make_env(regime, backlog=backlog, num_periods=num_periods)
    return run_episode(env, OraclePolicy(env, seed), seed)["profit"]


def evaluate(
    policies: dict[str, PolicyFactory],
    regimes: Iterable[str] = ("stationary",),
    seeds: Iterable[int] = PAPER_SEEDS,
    *,
    backlog: bool = True,
    num_periods: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate every policy on every regime x seed.  Returns a tidy DataFrame."""
    rows = []
    for regime in regimes:
        for seed in seeds:
            ceiling = oracle_profit(regime, int(seed), backlog, num_periods)
            for name, make_policy in policies.items():
                env = make_env(regime, backlog=backlog, num_periods=num_periods)
                env.reset(seed=int(seed))  # so policies that read env state at init see the right setup
                t0 = time.perf_counter()
                kpis = run_episode(env, make_policy(env, int(seed)), int(seed))
                rows.append(
                    {
                        "policy": name,
                        "regime": regime,
                        "seed": int(seed),
                        **kpis,
                        "oracle_profit": ceiling,
                        "pct_of_oracle": 100.0 * kpis["profit"] / ceiling if ceiling else np.nan,
                        "seconds": time.perf_counter() - t0,
                    }
                )
        if verbose:
            part = pd.DataFrame([r for r in rows if r["regime"] == regime])
            summary = part.groupby("policy")["pct_of_oracle"].agg(["mean", "std"]).round(1)
            print(f"[{regime}] % of oracle (mean, std over {len(list(seeds))} seeds):\n{summary}\n")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of % of oracle per policy x regime (the headline table)."""
    g = df.groupby(["policy", "regime"])["pct_of_oracle"]
    return pd.DataFrame({"mean": g.mean().round(1), "std": g.std().round(1), "n": g.count()}).reset_index()
