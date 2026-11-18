"""Random-policy floor for the results tables (Baheri's guide, slide 23), fixed in
claude/design-review-debugging-ladder-2026-11-16.md before running.

"Random" orders a uniform 0-100 units on every link every period: the range the RL agents
act in.  (The raw simulator's action space goes to 3,200 units per link, which would make
the floor meaningless.)  The action-sampling seed is the evaluation seed.  Plain (s,S) is
scored alongside as a reference row.

Usage (repo root)::

    python scripts/random_floor.py

Scores, for both cost structures (configs/experiment.yaml, experiment_lostsales.yaml):
    synthetic   every test regime, the 10 evaluation seeds, 60-period episodes (long_horizon: 100)
    M5-future   the 50 + 200 held-out Walmart windows (60 periods each)
Writes results/random_floor/{scores,summary}.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from invshift.envs import REGIMES, m5_windows  # noqa: E402
from invshift.evaluate import evaluate  # noqa: E402
from invshift.policies import SSPolicy  # noqa: E402
from invshift.policies.base import Policy  # noqa: E402

OUT = ROOT / "results" / "random_floor"
MAX_ORDER = 100.0


class UniformRandom(Policy):
    """Uniform order in [0, 100] units per link per period: an untrained agent's range."""

    name = "random"

    def __init__(self, env, seed: int):
        self.rng = np.random.default_rng(seed)
        self.n = env.action_space.shape[0]

    def act(self, obs, t):
        return self.rng.uniform(0.0, MAX_ORDER, self.n)


POLICIES = {"random": lambda env, s: UniformRandom(env, s), "sS": lambda env, s: SSPolicy(env)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for cost, cfg in (("backlog", "experiment.yaml"), ("lostsales", "experiment_lostsales.yaml")):
        exp = yaml.safe_load((ROOT / "configs" / cfg).read_text())
        backlog, seeds = bool(exp["backlog"]), [int(s) for s in exp["eval_seeds"]]
        for r in exp["test_regimes"]:
            if r == "m5":   # the 50 in-sample-period windows: one replayed window per eval seed
                cells = [(f"m5:{k}", [k], None) for k in range(len(m5_windows()))]
            else:
                cells = [(r, seeds, REGIMES[r].get("num_periods") or 60)]
            for reg, sd, T in cells:
                d = evaluate(POLICIES, regimes=[reg], seeds=sd, backlog=backlog, num_periods=T, verbose=False)
                d["regime"], d["set"], d["cost"] = r, "synthetic" if r != "m5" else "m5", cost
                parts.append(d)
        for tset in ("m5future", "m5future2"):
            for k in range(len(m5_windows(tset))):
                d = evaluate(POLICIES, regimes=[f"{tset}:{k}"], seeds=[k], backlog=backlog, verbose=False)
                d["regime"], d["set"], d["cost"] = "m5future_all250", tset, cost
                parts.append(d)
        print(f"{cost}: done", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(OUT / "scores.csv", index=False)

    s = (df.groupby(["cost", "regime", "policy"])
           .agg(pct_of_oracle_mean=("pct_of_oracle", "mean"), profit=("profit", "sum"),
                oracle=("oracle_profit", "sum"), episodes=("profit", "size"))
           .reset_index())
    s["profit_ratio"] = 100 * s.profit / s.oracle
    s = s.drop(columns=["profit", "oracle"])
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["cost", "regime"], columns="policy",
                        values=["pct_of_oracle_mean", "profit_ratio"]).round(1).to_string())


if __name__ == "__main__":
    main()
