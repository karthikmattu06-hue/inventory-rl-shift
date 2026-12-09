"""Draw the three result figures of the Phase 2 paper.

Usage (repo root, venv active)::

    python scripts/plot_paper_figures.py

Reads   results/stage2_scores.csv, results/ckpt/synthetic_backlog/stage2_scores.csv
        results/learning_curves/<run>/seed*.csv (copies of the training logs)
        and results/paper/demo_window.json
Writes  results/paper/fig_learning_curves.png   (Fig. 2)
        results/paper/fig_steady_trained.png    (Fig. 3)
        results/paper/fig_randomised.png        (Fig. 4)
        results/paper/fig_demo.png              (Fig. 5)

All scores are profit as a percentage of the oracle's profit on the same demand
path (60-period episodes, backlog).  Intervals are 95% percentile bootstrap
intervals that resample training seeds and demand paths (10,000 rounds, seed 0).
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper"
C = {"ss": "#333333", "ss10": "#aaaaaa", "ppo": "#1f77b4", "sac": "#e07b00", "hyb": "#2a9d5c", "hist": "#8e44ad"}
EK = {"elinewidth": 0.6, "ecolor": "#222222"}
CI = Line2D([], [], color="#222222", marker="|", ms=8, mew=0.8, lw=0)  # legend entry for the interval lines
W = 0.26  # bar width

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})


def matrix(df, policy, regime):
    """Scores as an array (training runs x demand paths).  A classical rule has one row."""
    d = df[(df.policy == policy) & (df.regime == regime)].assign(train_seed=lambda x: x.train_seed.fillna(-1))
    return d.pivot(index="train_seed", columns="eval_seed", values="pct_of_oracle").values


def boot_mean(rng, m, rounds=10000):
    r, c = m.shape
    s = [m[rng.integers(0, r, r)][:, rng.integers(0, c, c)].mean() for _ in range(rounds)]
    return m.mean(), *np.percentile(s, [2.5, 97.5])


def boot_paired(rng, a, b, rounds=10000):
    """Mean of a minus mean of b, with both sides scored on the same resampled demand paths."""
    n, out = a.shape[1], []
    for _ in range(rounds):
        j = rng.integers(0, n, n)
        out.append(a[rng.integers(0, len(a), len(a))][:, j].mean() - b[:, j].mean())
    return a.mean() - b.mean(), *np.percentile(out, [2.5, 97.5])


def curves(rel):
    files = sorted(glob.glob(str(ROOT / "results" / "learning_curves" / rel / "seed*.csv")))
    d = pd.concat([pd.read_csv(f).assign(seed=i) for i, f in enumerate(files)])
    return d.pivot(index="timesteps", columns="seed", values="pct_of_oracle_mean")


def fig_learning_curves():
    ppo, sac, hd = curves("ppo_t60"), curves("sac_t60"), curves("ppo_hist5_dr_t60_ckpt")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True, gridspec_kw={"wspace": 0.1})
    for d, c, n in [(ppo, C["ppo"], "PPO"), (sac, C["sac"], "SAC")]:
        d = d[d.index > 0]
        ax[0].plot(d.index / 1e6, d.values, color=c, lw=0.4, alpha=0.35)
        ax[0].plot(d.index / 1e6, d.mean(axis=1), color=c, lw=1.3, label=n)
    ax[0].set_xscale("log")
    ax[0].set_xticks([0.02, 0.1, 0.3, 1])
    ax[0].set_xticklabels(["20k", "100k", "300k", "1M"])
    ax[0].minorticks_off()
    ax[0].set_title("Stationary training")
    thin = Line2D([], [], color="#777777", lw=0.5, alpha=0.6)
    thick = Line2D([], [], color="#777777", lw=1.3)
    h0, l0 = ax[0].get_legend_handles_labels()
    ax[0].legend(h0, l0, loc="lower right")
    ax[1].plot(hd.index / 1e6, hd.values, color=C["hist"], lw=0.5, alpha=0.45)
    ax[1].plot(hd.index / 1e6, hd.mean(axis=1), color=C["hist"], lw=1.3)
    dots = ax[1].scatter(hd.idxmax() / 1e6, hd.max(), s=10, color=C["hist"], zorder=3)
    ax[1].set_title("Randomised PPO+history")
    ax[1].legend([thick, thin, dots], ["mean of 5 seeds", "single seed", "best checkpoint"], loc="lower right")
    ax[1].set_xticks([0, 0.5, 1])
    ax[1].set_xticklabels(["0", "500k", "1M"])
    ax[0].set_ylim(0, 100)  # the first, negative scores are cut off
    ax[0].set_ylabel("Profit (% of oracle)")
    for a in ax:
        a.set_xlabel("Training steps")
    fig.savefig(OUT / "fig_learning_curves.png")
    plt.close(fig)


def fig_steady_trained(sc):
    rng = np.random.default_rng(0)
    regs = ["stationary", "seasonal", "heavy_tailed", "long_horizon", "trend", "shock", "decline", "drop"]
    labels = ["Stationary", "Seasonal", "Heavy-tailed", "Long horizon", "Trend up", "Shock ×2", "Decline", "Drop ×0.5"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(regs))
    ax.axvspan(3.5, 7.5, color="#f3e9df", lw=0, zorder=0)
    ax.axhline(0, color="#333333", lw=0.6)
    for i, (p, n, c) in enumerate([("ppo", "PPO", C["ppo"]), ("sac", "SAC", C["sac"]), ("residual5", "Hybrid", C["hyb"])]):
        v = np.array([boot_paired(rng, matrix(sc, p, r), matrix(sc, "sS_blind", r)) for r in regs])
        ax.bar(x + (i - 1) * W, v[:, 0], W, color=c, label=n, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=EK)
        print(n, "minus (s,S):", dict(zip(regs, np.round(v[:, 0], 1))))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Profit gap to the (s,S) rule\n(points of % of oracle profit)")
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylim(-85, 36)
    ax.text(1.5, 20, "average demand\nstays near 20", ha="center", va="center", fontsize=7, color="#555555")
    ax.text(5.5, 20, "average demand\nmoves away", ha="center", va="center", fontsize=7, color="#555555")
    ax.text(-0.4, -22, "0 = same profit as (s,S)\nbelow 0 = RL earns less", fontsize=7, color="#555555", va="center")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [CI], l + ["95% confidence\ninterval"], loc="lower left", handlelength=1)
    fig.savefig(OUT / "fig_steady_trained.png")
    plt.close(fig)


def fig_randomised(sc, ck):
    rng = np.random.default_rng(0)
    regs = ["stationary", "trend", "shock", "decline", "drop"]
    series = [("sS_blind", sc, "(s,S) rule", C["ss"]), ("sS_plus10", sc, "(s,S) + 10 extra units", C["ss10"]),
              ("ppo_hist5_dr_best", ck, "PPO+history, randomised", C["hist"])]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(regs))
    for i, (p, d, n, c) in enumerate(series):
        v = np.array([boot_mean(rng, matrix(d, p, r)) for r in regs])
        ax.bar(x + (i - 1) * W, v[:, 0], W, color=c, label=n, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=EK)
        for xi, (m, _, hi) in zip(x + (i - 1) * W, v):
            ax.text(xi, hi + 1.5, f"{m:.0f}", ha="center", va="bottom", fontsize=7)
        print(n, np.round(v, 1).tolist())
    ax.set_xticks(x)
    ax.set_xticklabels(["Stationary", "Trend up", "Shock ×2", "Decline", "Drop ×0.5"])
    ax.set_xlabel("Test demand condition")
    ax.set_ylabel("Profit (% of oracle profit)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [CI], l + ["95% confidence interval"], loc="lower left", ncol=2, columnspacing=0.8,
              handlelength=1, bbox_to_anchor=(-0.12, 1.0))
    fig.savefig(OUT / "fig_randomised.png")
    plt.close(fig)


def fig_demo():
    """One real Walmart test window, the tuned (s,S) rule against tuned PPO (training seed 0).

    The window was fixed before either policy was scored on it.  The traces were saved for the
    final presentation and are kept in results/paper/demo_window.json.
    """
    import json

    d = json.loads((OUT / "demo_window.json").read_text())
    ss, ppo = d["sS"], d["PPO (B2, seed 0)"]
    days = np.arange(1, len(d["demand"]) + 1)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.axhline(0, color="#333333", lw=0.6)
    ax.plot(days, d["demand"], color="#999999", lw=1, label="Customer demand")
    ax.plot(days, ss["net_retail"], color=C["ss"], lw=1.3, label="(s,S) retailer stock")
    ax.plot(days, ppo["net_retail"], color=C["ppo"], lw=1.3, label="PPO retailer stock")
    ax.text(60, -8, "below 0 = customers waiting", ha="right", va="top", fontsize=7, color="#555555")
    ax.set_xlabel("Day")
    ax.set_ylabel("Units")
    ax.set_xlim(1, 60)
    ax.set_ylim(-60, 125)
    ax.legend(loc="upper center", ncol=2, columnspacing=1, handlelength=1.5)
    fig.savefig(OUT / "fig_demo.png")
    plt.close(fig)
    print(f"demo window, percent of oracle: (s,S) {100 * ss['profit'] / d['oracle']:.1f}, PPO {100 * ppo['profit'] / d['oracle']:.1f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(ROOT / "results" / "stage2_scores.csv")
    ck = pd.read_csv(ROOT / "results" / "ckpt" / "synthetic_backlog" / "stage2_scores.csv")
    fig_learning_curves()
    fig_steady_trained(sc)
    fig_randomised(sc, ck)
    fig_demo()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
