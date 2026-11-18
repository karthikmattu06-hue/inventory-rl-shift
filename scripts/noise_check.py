"""Does PPO's leftover exploration noise bias its deterministic orders?  (Follow-up to the rung-2
newsvendor diagnosis, claude/debugging-ladder-results-2026-11-16.md.)

PPO optimises its NOISY policy; we evaluate its mean action.  On the newsvendor that gap was 8 units
while the noise was large.  This script reads each PPO model's learned noise and scores the same
model both ways on VALIDATION data only (never the test set):

    steady-demand models   stationary, tuning seeds 100-109, 60 periods
    M5 B2 models           the 100 val2 windows (m5val2), profit ratio

Usage (repo root)::

    python scripts/noise_check.py runs/ppo/ppo_t60 runs/ppo/ppo_b2final [--backlog/--lostsales]

Writes results/ladder/noise_check.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from invshift.envs import m5_windows  # noqa: E402
from invshift.evaluate import evaluate  # noqa: E402
from invshift.policies.rl import load_rl_policy  # noqa: E402


def score(run: Path, backlog: bool) -> list[dict]:
    cfg = json.loads((run / "run.json").read_text())
    std = np.exp(PPO.load(run / "model.zip", device="cpu").policy.log_std.detach().numpy()) / 2 * cfg["max_order"]
    pols = {"deterministic": load_rl_policy(run), "noisy": load_rl_policy(run, stochastic=True)}
    if cfg["train_regime"].startswith("m5train"):
        val = "m5val2" if cfg["train_regime"] == "m5train2" else "m5val"
        parts = [evaluate(pols, regimes=[f"{val}:{k}"], seeds=[k], backlog=backlog, verbose=False)
                 for k in range(len(m5_windows(val)))]
        where = val
    else:
        parts = [evaluate(pols, regimes=["stationary"], seeds=cfg["tuning_seeds"], backlog=backlog,
                          num_periods=60, verbose=False)]
        where = "stationary tuning seeds"
    d = pd.concat(parts)
    rows = []
    for mode, g in d.groupby("policy"):
        rows.append({"run": f"{run.parent.name}/{run.name}", "validation": where, "mode": mode,
                     "std_units_per_link": " / ".join(f"{v:.1f}" for v in std),
                     "profit_ratio": 100 * g.profit.sum() / g.oracle_profit.sum(),
                     "pct_of_oracle_mean": g.pct_of_oracle.mean(),
                     "fill_rate": g["fill_rate"].mean() if "fill_rate" in g else np.nan})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--lostsales", action="store_true")
    args = ap.parse_args()
    rows = []
    for folder in args.folders:
        for run in sorted(Path(folder).glob("seed*")):
            rows += score(run, backlog=not args.lostsales)
            print(rows[-2], rows[-1], sep="\n", flush=True)
    out = pd.DataFrame(rows)
    (ROOT / "results" / "ladder").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "ladder" / "noise_check.csv", index=False)
    print(out.pivot_table(index=["run", "std_units_per_link"], columns="mode", values="profit_ratio").round(1).to_string())


if __name__ == "__main__":
    main()
