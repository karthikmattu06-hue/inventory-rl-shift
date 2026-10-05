"""Stage 0: run the classical baselines on every regime and save the table + a figure.

    python scripts/run_baselines.py            # all regimes, 10 paper seeds (~2 min on CPU)
    python scripts/run_baselines.py --quick    # 3 seeds, for a smoke test

Outputs
    results/stage0_baselines.csv       one row per (policy, regime, seed)
    results/stage0_summary.csv         mean/std of % of oracle per policy x regime
    results/stage0_baselines.png       bar chart of the summary
    results/stage0_demand_regimes.png  what each demand regime looks like
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from invshift.envs import make_env, regime_mean_path
from invshift.evaluate import evaluate, run_episode, summarize
from invshift.policies import BaseStockPolicy, RandomPolicy, SSPolicy, ZeroPolicy

ROOT = Path(__file__).resolve().parents[1]


def plot_regimes(regimes: list[str], out: Path, seed: int = 42) -> None:
    """One panel per regime: expected demand (line) and one sampled path (dots)."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=False)
    for ax, regime in zip(axes.ravel(), regimes):
        env = make_env(regime)
        env.reset(seed=seed)
        run_episode(env, ZeroPolicy(env), seed)
        sampled = env.unwrapped.D[:, 0]
        ax.plot(regime_mean_path(regime), lw=2, label="expected")
        ax.plot(sampled, ".", ms=4, alpha=0.7, label=f"sampled (seed {seed})")
        ax.set_title(regime)
        ax.set_xlabel("period")
        ax.set_ylabel("customer demand")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Demand regimes: train on 'stationary', test on all six")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_summary(summary, regimes: list[str], out: Path) -> None:
    # The random policy loses thousands of percent and would flatten every other bar; keep it in the CSV only.
    summary = summary[summary.policy != "random"]
    policies = list(summary["policy"].unique())
    x = np.arange(len(regimes))
    w = 0.8 / len(policies)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, pol in enumerate(policies):
        sub = summary[summary.policy == pol].set_index("regime").reindex(regimes)
        ax.bar(x + i * w - 0.4 + w / 2, sub["mean"], w, yerr=sub["std"], capsize=3, label=pol)
    ax.axhline(100, color="k", lw=0.8, ls="--", label="oracle (100%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylabel("% of oracle profit (mean ± std over seeds)")
    ax.set_title("Classical baselines across demand regimes (Stage 0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds instead of 10")
    ap.add_argument("--config", default=ROOT / "configs" / "experiment.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    regimes = cfg["test_regimes"]
    seeds = cfg["eval_seeds"][:3] if args.quick else cfg["eval_seeds"]

    policies = {
        "random": lambda env, s: RandomPolicy(env, seed=s),
        "base_stock": lambda env, s: BaseStockPolicy(env),
        "sS": lambda env, s: SSPolicy(env),
        "base_stock_informed": lambda env, s: BaseStockPolicy(env, blind=False),
        "sS_informed": lambda env, s: SSPolicy(env, blind=False),
    }
    df = evaluate(policies, regimes=regimes, seeds=seeds, backlog=cfg["backlog"])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "stage0_baselines.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "stage0_summary.csv", index=False)
    print(summary.pivot(index="policy", columns="regime", values="mean").reindex(columns=regimes).round(1).to_string())
    plot_summary(summary, regimes, out / "stage0_baselines.png")
    plot_regimes(regimes, out / "stage0_demand_regimes.png")
    print(f"\nSaved tables and figures to {out}/")


if __name__ == "__main__":
    main()
