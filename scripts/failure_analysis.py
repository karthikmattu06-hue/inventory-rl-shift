"""Stage 5 failure analysis: what each policy DOES, period by period, when demand shifts.

Usage (repo root, venv active)::

    python scripts/failure_analysis.py

The Stage 2 tables say how much profit each policy loses under a shift.  This
script shows the behaviour behind those numbers.  For each policy and regime it
replays every episode of the evaluation grid (5 training runs x 10 demand
paths for RL, 10 paths for the rules; 60-period episodes, models trained on
60-period episodes) and averages, for each period:

    demand             customers arriving at the retailer
    order_link1..3     units ordered by the retailer / distributor / factory
    onhand_retail..    stock on hand at each stage at the end of the period
    pipeline           units in transit on the two 4-period links
    backlog            customers waiting at the retailer
    profit             profit earned in the period (all stages)

The supply chain, for reading the columns:

    factory --(link 2, 4 periods)--> distributor --(link 1, 4 periods)--> retailer --> customers
    link 3 is the factory's own production order (arrives at once, at most 100 per period)

So a unit ordered by the distributor today reaches a customer 8 periods later
at the earliest.  Under a trend, a policy has to order for demand 8 periods
ahead; one that orders for today's demand falls behind and never catches up.

Writes, into results/
    stage5_period_means.csv     the per-period averages (long format)
    stage5_windows.csv          the same, averaged over thirds of the episode (trend) and
                                before / after / long after the shock
    failure_trend_shock.png/pdf production, stock in the system, backlog and profit over time
    stage5_horizon.csv          the same trained policies scored on longer episodes (shock: 30, 60,
                                100 periods; trend: 30, 60), with the paired difference from (s,S)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from invshift.envs import make_env, regime_mean_path
from invshift.evaluate import evaluate, run_episode
from invshift.policies import OraclePolicy, SSPolicy
from invshift.policies.control import OffsetSSPolicy
from invshift.policies.rl import load_rl_policy
from invshift.stats import paired_difference

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REGIMES = ["stationary", "trend", "shock"]

# name -> list of (train_seed, factory).  Rules and the oracle have one entry.
# Baseline models: trained on 60-period episodes (configs/final60_*.yaml).
RL_FOLDERS = {"ppo": "runs/ppo/ppo_t60", "sac": "runs/sac/sac_t60", "residual5": "runs/ppo/residual5_t60",
              "ppo_dr": "runs/ppo/ppo_dr_t60", "ppo_hist5_dr": "runs/ppo/ppo_hist5_dr_t60",
              "residual5_dr": "runs/ppo/residual5_dr_t60"}
EVAL_PERIODS = 60  # the study's baseline episode length (the benchmark's default is 30)
RULES = {
    "oracle": lambda env, s: OraclePolicy(env, s),
    "sS_blind": lambda env, s: SSPolicy(env, blind=True),
    "sS_plus3": lambda env, s: OffsetSSPolicy(env, 3),
}

# Figure: three policies + the oracle.  Validated categorical slots 1-3; the oracle is grey and dashed.
FIG = {"ppo": ("PPO", "#2a78d6", "-"), "sac": ("SAC", "#eb6834", "-"), "sS_blind": ("(s,S)", "#1baf7a", "-"),
       "oracle": ("Oracle", "#6b6a63", (0, (4, 3)))}
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"


def policies() -> dict[str, list]:
    out = {name: [(-1, f)] for name, f in RULES.items()}
    for name, folder in RL_FOLDERS.items():
        runs = sorted((ROOT / folder).glob("seed*/run.json"))
        if runs:  # skip variants that have not been trained on this machine
            out[name] = [(int(r.parent.name.removeprefix("seed")), load_rl_policy(r.parent)) for r in runs]
    return out


def episode_arrays(factory, regime: str, seed: int, backlog: bool) -> dict[str, np.ndarray]:
    """Play one episode, then read the simulator's own per-period records."""
    env = make_env(regime, backlog=backlog, num_periods=EVAL_PERIODS)
    env.reset(seed=seed)
    run_episode(env, factory(env, seed), seed)
    core = env.unwrapped
    T = core.period
    onhand = core.X[1 : T + 1]  # stock after each period; columns are nodes 0..4
    return {
        "demand": core.D[:T, 0],
        "order_link1": core.action_log[:T, 0],  # retailer orders from distributor
        "order_link2": core.action_log[:T, 1],  # distributor orders from factory
        "order_link3": core.action_log[:T, 2],  # factory production
        "onhand_retail": onhand[:, 1],
        "onhand_dist": onhand[:, 2],
        "onhand_factory": onhand[:, 3],
        "pipeline": core.Y[1 : T + 1, :2].sum(axis=1),  # in transit on the two 4-period links
        "backlog": core.U[:T, 0],
        "profit": core.P[:T].sum(axis=1),
    }


def collect(backlog: bool, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for name, runs in policies().items():
        for regime in REGIMES:
            eps = [episode_arrays(f, regime, s, backlog) for _, f in runs for s in seeds]
            mean = {k: np.mean([e[k] for e in eps], axis=0) for k in eps[0]}
            df = pd.DataFrame(mean)
            df.insert(0, "t", np.arange(len(df)))
            df.insert(0, "regime", regime)
            df.insert(0, "policy", name)
            df["n_episodes"] = len(eps)
            rows.append(df)
        print(f"  {name}: done")
    out = pd.concat(rows, ignore_index=True)
    out["system_stock"] = out[["onhand_retail", "onhand_dist", "onhand_factory", "pipeline"]].sum(axis=1)
    return out


def windows(pm: pd.DataFrame) -> pd.DataFrame:
    """Average the per-period means over the windows the story is told in."""
    T = EVAL_PERIODS
    spans = {"stationary": [("all", 0, T)],
             "trend": [(f"0-{T // 3 - 1}", 0, T // 3), (f"{T // 3}-{2 * T // 3 - 1}", T // 3, 2 * T // 3),
                       (f"{2 * T // 3}-{T - 1}", 2 * T // 3, T)],
             "shock": [("0-14 before", 0, 15), ("15-29 after", 15, 30), (f"30-{T - 1} later", 30, T)]}
    cols = ["demand", "order_link1", "order_link2", "order_link3", "system_stock", "onhand_retail", "backlog", "profit"]
    rows = []
    for (pol, reg), g in pm.groupby(["policy", "regime"], sort=False):
        for label, a, b in spans[reg]:
            w = g[(g.t >= a) & (g.t < b)]
            rows.append({"policy": pol, "regime": reg, "periods": label, **{c: round(w[c].mean(), 1) for c in cols}})
    return pd.DataFrame(rows)


def plot(pm: pd.DataFrame) -> None:
    # Production and profit are shown as running totals: per-period values jump around
    # ((s,S) orders in batches), and the running total is what the final score adds up.
    pm = pm.copy()
    pm["cum_production"] = pm.groupby(["policy", "regime"])["order_link3"].cumsum()
    pm["cum_profit"] = pm.groupby(["policy", "regime"])["profit"].cumsum()
    panels = [("cum_production", "units produced so far\n(factory)"),
              ("system_stock", "stock in the system\n(on hand + in transit)"),
              ("backlog", "customers waiting\n(backlog)"),
              ("cum_profit", "profit so far")]
    cols = [("trend", "Trend"), ("shock", "Shock")]
    fig, axes = plt.subplots(len(panels), len(cols), figsize=(7.2, 7.4), dpi=200, sharex=True)
    for j, (reg, title) in enumerate(cols):
        mu = regime_mean_path(reg, EVAL_PERIODS)
        for i, (col, ylabel) in enumerate(panels):
            ax = axes[i, j]
            if col == "cum_production":
                ax.plot(np.cumsum(mu), color=INK, lw=1, ls=":", label="demand so far (mean)", zorder=1)
            for pol, (name, color, ls) in FIG.items():
                g = pm[(pm.policy == pol) & (pm.regime == reg)]
                if not g.empty:
                    ax.plot(g.t, g[col], color=color, lw=2 if pol != "oracle" else 1.5, ls=ls, label=name, zorder=3)
            if reg == "shock":
                ax.axvline(15, color=MUTED, lw=0.8, zorder=0)
            if i == 0:
                ax.set_title(title, fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK)
            if i == len(panels) - 1:
                ax.set_xlabel("period", fontsize=8.5, color=INK)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"failure_trend_shock.{ext}", bbox_inches="tight")
    plt.close(fig)


# Episode lengths for the horizon check.  Trend stops at 60 because demand would pass the
# factory's capacity (100 per period) soon after: 20 * (1 + 0.05 * 59) = 79 at period 59.
HORIZONS = [("shock", 30), ("shock", 60), ("shock", 100), ("trend", 30), ("trend", 60)]


def horizon_check(backlog: bool, seeds: list[int], reps: int = 5000) -> pd.DataFrame:
    """Does a result depend on the episode ending at period 30?

    The benchmark's episodes last 30 periods and the pipeline is 8 periods
    long, so stock ordered late in the episode can never be sold: within the
    episode it is pure cost.  A policy that does NOT react to a demand increase
    therefore looks cheap at 30 periods.  Here the same trained policies (no
    retraining) are scored on the same regimes with longer episodes, where
    failing to raise production has time to show up as lost sales.
    """
    pols = {k: v for k, v in policies().items() if k != "oracle"}
    rows = []
    for regime, T in HORIZONS:
        mats = {}
        for name, runs in pols.items():
            per_run = []
            for _, f in runs:
                df = evaluate({name: f}, regimes=[regime], seeds=seeds, backlog=backlog, num_periods=T, verbose=False)
                per_run.append(df.sort_values("seed")[["pct_of_oracle", "fill_rate"]].to_numpy())
            arr = np.array(per_run)  # runs x paths x 2
            mats[name] = arr[:, :, 0]
            rows.append({"regime": regime, "periods": T, "policy": name, "pct_of_oracle": arr[:, :, 0].mean(),
                         "fill_rate": arr[:, :, 1].mean()})
        for name in pols:
            if name != "sS_blind":
                d, _ = paired_difference(mats[name], mats["sS_blind"], reps=reps)
                for r in rows:
                    if r["regime"] == regime and r["periods"] == T and r["policy"] == name:
                        r.update(diff_vs_sS=d.value, diff_lo=d.lo, diff_hi=d.hi)
        print(f"  {regime}, {T} periods: done")
    return pd.DataFrame(rows)


def main() -> None:
    exp = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    seeds = [int(s) for s in exp["eval_seeds"]]
    pm = collect(bool(exp["backlog"]), seeds)
    pm.to_csv(RESULTS / "stage5_period_means.csv", index=False)
    w = windows(pm)
    w.to_csv(RESULTS / "stage5_windows.csv", index=False)
    plot(pm)
    pd.set_option("display.width", 200)
    for reg in REGIMES:
        print(f"\n{reg}: averages per period over the window")
        print(w[w.regime == reg].drop(columns="regime").to_string(index=False))
    print("\nhorizon check (same trained policies, longer episodes)")
    hz = horizon_check(bool(exp["backlog"]), seeds)
    hz.to_csv(RESULTS / "stage5_horizon.csv", index=False)
    show = hz.copy()
    show["score"] = show["pct_of_oracle"].round(1)
    show["vs (s,S)"] = [("" if pd.isna(r.get("diff_vs_sS")) else f"{r['diff_vs_sS']:+.1f} [{r['diff_lo']:+.1f}, {r['diff_hi']:+.1f}]")
                        for _, r in show.iterrows()]
    show["fill"] = show["fill_rate"].round(2)
    print("\n% of oracle, difference from (s,S) in points [95% CI], share of demand served\n")
    print(show[["regime", "periods", "policy", "score", "vs (s,S)", "fill"]].to_string(index=False))
    print("\nwrote results/stage5_period_means.csv, stage5_windows.csv, stage5_horizon.csv, failure_trend_shock.png/.pdf")


if __name__ == "__main__":
    main()
