"""Stage 6 check: does training on 60-period episodes change the conclusions?

Usage (repo root, venv active, after training configs/stage6_train60.yaml)::

    python scripts/check_train_length.py

Background.  Every model so far was trained on the benchmark's 30-period
episodes.  Scoring moved to 60 periods because a 30-period episode cannot
show whether a policy adapts to a lasting demand change.  That leaves a fair
objection: the learned policies are now tested on longer episodes than they
were trained on, while the classical rules do not depend on episode length.

This script answers it for three policies (PPO, PPO with randomised training,
the hybrid with randomised training).  Each exists in two versions that differ
ONLY in training-episode length, 30 or 60 periods.  Both are scored on
60-period episodes, on the same demand paths, against the same oracle.

Reading the output: "60 - 30" is the paired difference in points of % of the
oracle [95% bootstrap interval].  An interval that includes 0 means training
length made no reliable difference for that policy and regime.

Writes results/stage6_train_length.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift.evaluate import evaluate
from invshift.policies import SSPolicy
from invshift.policies.control import OffsetSSPolicy
from invshift.policies.rl import load_rl_policy
from invshift.stats import interval, paired_difference

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EVAL_PERIODS = 60
REGIMES = ["stationary", "trend", "seasonal", "shock", "heavy_tailed"]

# (label, folder of the 30-period-trained runs, folder of the 60-period-trained runs)
PAIRS = [
    ("PPO", "runs/ppo/final", "runs/ppo/ppo_t60"),
    ("PPO, randomised training", "runs/ppo/ppo_dr", "runs/ppo/ppo_dr_t60"),
    ("Hybrid, randomised training", "runs/ppo/residual5_dr", "runs/ppo/residual5_dr_t60"),
]
RULES = {"(s,S)": lambda env, s: SSPolicy(env, blind=True), "(s,S) + 3 units": lambda env, s: OffsetSSPolicy(env, 3)}


def rl_matrix(folder: str, regime: str, seeds: list[int], backlog: bool) -> np.ndarray | None:
    """(training runs x demand paths) matrix of % of oracle at EVAL_PERIODS, or None if not trained."""
    runs = sorted((ROOT / folder).glob("seed*/run.json"))
    if not runs:
        return None
    rows = []
    for r in runs:
        df = evaluate({"p": load_rl_policy(r.parent)}, regimes=[regime], seeds=seeds, backlog=backlog,
                      num_periods=EVAL_PERIODS, verbose=False)
        rows.append(df.sort_values("seed")["pct_of_oracle"].to_numpy())
    return np.array(rows)


def main() -> None:
    exp = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    seeds, backlog = [int(s) for s in exp["eval_seeds"]], bool(exp["backlog"])
    rows = []
    for regime in REGIMES:
        rules = evaluate(RULES, regimes=[regime], seeds=seeds, backlog=backlog, num_periods=EVAL_PERIODS, verbose=False)
        sS = rules[rules.policy == "(s,S)"].sort_values("seed")["pct_of_oracle"].to_numpy()[None, :]
        for name in RULES:
            m = rules[rules.policy == name].sort_values("seed")["pct_of_oracle"].to_numpy()[None, :]
            rows.append({"regime": regime, "policy": name, "trained_on": "-", "score": m.mean()})
        for label, f30, f60 in PAIRS:
            m30, m60 = rl_matrix(f30, regime, seeds, backlog), rl_matrix(f60, regime, seeds, backlog)
            for tag, m in (("30", m30), ("60", m60)):
                if m is None:
                    continue
                e = interval(m)
                d, _ = paired_difference(m, sS)
                rows.append({"regime": regime, "policy": label, "trained_on": tag, "score": e.value, "lo": e.lo, "hi": e.hi,
                             "vs_sS": d.value, "vs_sS_lo": d.lo, "vs_sS_hi": d.hi})
            if m30 is not None and m60 is not None:
                d, _ = paired_difference(m60, m30)
                rows[-1].update(diff_60_minus_30=d.value, diff_lo=d.lo, diff_hi=d.hi)
        print(f"  {regime}: done")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "stage6_train_length.csv", index=False)

    def ci(v, lo, hi):
        return "" if pd.isna(v) else f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    show = pd.DataFrame({
        "regime": out["regime"], "policy": out["policy"], "trained on": out["trained_on"], "score": out["score"].round(1),
        "vs (s,S)": [ci(r.get("vs_sS"), r.get("vs_sS_lo"), r.get("vs_sS_hi")) for _, r in out.iterrows()],
        "60 - 30": [ci(r.get("diff_60_minus_30"), r.get("diff_lo"), r.get("diff_hi")) for _, r in out.iterrows()],
    })
    print(f"\nall policies scored on {EVAL_PERIODS}-period episodes; % of oracle; differences in points [95% CI]\n")
    print(show.to_string(index=False))
    print("\nwrote results/stage6_train_length.csv")


if __name__ == "__main__":
    main()
