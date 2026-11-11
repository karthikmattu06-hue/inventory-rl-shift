"""The trade-off figure: does any learned policy beat simply holding more stock?

Usage (repo root, venv active, after scripts/report_stage2.py)::

    python scripts/plot_tradeoff.py

Reads results/stage2_headline.csv (and stage2_ablation_norm.csv if present).
Writes results/tradeoff.png and results/tradeoff.pdf.

How to read it
--------------
Every panel has the same x-axis: profit on stationary demand (the regime
every policy was trained or tuned on).  The y-axis is profit under one shifted
regime: the two rising shifts, the 50 real M5 windows, and the two falling shifts.  Everything is % of the oracle, with 95%
bootstrap intervals as thin bars on both axes.

The green line is the no-learning reference: the blind (s,S) rule plus k extra
units per link per period, k = 0..5.  Each step along it buys robustness to
rising demand and costs profit on stationary demand.  A learned policy that
sits ABOVE or to the RIGHT of this line has found a better trade-off than
just holding more stock; one on or below it has not.

Hollow markers are the same policy trained on randomised demand (Stage 4);
the arrow runs from the stationary-trained version to it.  Points are
identified by marker shape and fill plus the legend, not by labels on the
plot, because several sit close together.

Base-stock and "order 20" score 72-76% on stationary demand and are left off
so the axis stays readable; they are in the tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"
CURVE = "#1baf7a"  # (s,S) family: same hue as (s,S) in the drop figure
# Learned policies: validated categorical slots + distinct markers (identity never by colour alone).
POINTS = {
    "ppo": ("PPO", "#2a78d6", "o"),
    "sac": ("SAC", "#eb6834", "s"),
    "residual5": ("Hybrid ±5", "#e87ba4", "v"),
    "ppo_hist5": ("PPO + history", "#eda100", "^"),
    "ppo_fixed": ("PPO, fixed-scale", "#008300", "P"),
}
# Stage 4: the same policy trained on randomised demand.  Drawn as a hollow marker in the base
# policy's colour, with an arrow from the base point, so the figure shows which way training
# on varied demand moved it.  (policy, base policy, label)
DR_POINTS = [("ppo_dr", "ppo", "PPO, randomised"), ("residual5_dr", "residual5", "Hybrid, randomised"),
             ("ppo_hist5_dr", "ppo_hist5", "PPO + history, randomised")]
# The in-distribution reference (PPO trained on test-strength shifts) is left off: it scores about
# 10 points lower on stationary demand, so including it would squeeze every other point together.
# It is reported in the tables (results/stage2_headline.*, stage4_paired.*).
OFFSET_KS = (1, 2, 3, 4, 5, 10, 20, 30)
OFFSETS = ["sS_blind"] + [f"sS_plus{k}" for k in OFFSET_KS]
# Nudges (points) for the direct labels so they do not sit on top of markers; tuned by eye.
LABEL_OFFSET = {"ppo": (6, 4), "sac": (6, -9), "residual5": (6, -10), "ppo_hist5": (6, 4), "ppo_fixed": (6, 4)}


def load() -> pd.DataFrame:
    head = pd.read_csv(RESULTS / "stage2_headline.csv")[["policy", "regime", "value", "lo", "hi"]]
    abl_path = RESULTS / "stage2_ablation_norm.csv"
    if abl_path.exists():
        abl = pd.read_csv(abl_path).rename(columns={"variant": "policy", "score": "value", "score_lo": "lo", "score_hi": "hi"})
        abl = abl[abl.policy == "ppo_fixed"][["policy", "regime", "value", "lo", "hi"]]
        head = pd.concat([head, abl], ignore_index=True)
    return head


def panel(ax, df: pd.DataFrame, regime: str, title: str, label_points: bool) -> None:
    def get(pol, reg):
        r = df[(df.policy == pol) & (df.regime == reg)]
        return None if r.empty else r.iloc[0]

    # Reference curve: (s,S) + k.
    xs, ys = [], []
    for k, pol in enumerate(OFFSETS):
        x, y = get(pol, "stationary"), get(pol, regime)
        if x is None or y is None:
            continue
        xs.append(x.value)
        ys.append(y.value)
    ax.plot(xs, ys, color=CURVE, lw=2, zorder=2, label="(s,S) + k extra units, k = 0 to 30")
    ax.scatter(xs, ys, color=CURVE, s=16, zorder=3, edgecolor="white", linewidth=1)
    if xs:  # label only the two ends; the legend names the line
        ax.annotate("(s,S)", (xs[0], ys[0]), textcoords="offset points", xytext=(6, -3), fontsize=7, color=INK)
        ax.annotate(f"+{OFFSET_KS[len(xs) - 2]}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-4, 6),
                    fontsize=7, color=MUTED)

    # Learned policies with 95% intervals on both axes.
    for pol, (name, color, marker) in POINTS.items():
        x, y = get(pol, "stationary"), get(pol, regime)
        if x is None or y is None:
            continue
        ax.errorbar(x.value, y.value, xerr=[[x.value - x.lo], [x.hi - x.value]], yerr=[[y.value - y.lo], [y.hi - y.value]],
                    fmt="none", ecolor=color, elinewidth=1, alpha=0.7, zorder=3)
        ax.scatter(x.value, y.value, color=color, marker=marker, s=46, zorder=4, edgecolor="white", linewidth=1.2, label=name)
        if label_points:
            ax.annotate(name, (x.value, y.value), textcoords="offset points", xytext=LABEL_OFFSET[pol], fontsize=7, color=INK)

    for pol, base, name in DR_POINTS:
        x, y, bx, by = get(pol, "stationary"), get(pol, regime), get(base, "stationary"), get(base, regime)
        if x is None or y is None or bx is None:
            continue
        _, color, marker = POINTS[base]
        ax.annotate("", xy=(x.value, y.value), xytext=(bx.value, by.value), zorder=3,
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1, shrinkA=5, shrinkB=5))
        ax.errorbar(x.value, y.value, xerr=[[x.value - x.lo], [x.hi - x.value]], yerr=[[y.value - y.lo], [y.hi - y.value]],
                    fmt="none", ecolor=color, elinewidth=1, alpha=0.7, zorder=3)
        ax.scatter(x.value, y.value, facecolor="white", edgecolor=color, marker=marker, s=40, linewidth=1.6, zorder=5, label=name)
        if label_points:
            ax.annotate(name, (x.value, y.value), textcoords="offset points", xytext=(6, 4), fontsize=7, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("stationary demand, % of oracle", fontsize=8.5, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7.5)


# Short titles: five panels share a 7.2-inch-wide figure.  The regimes are defined in the paper.
PANELS = [("trend", "Trend (rising)"), ("shock", "Shock (×2 at period 15)"), ("m5", "M5 real demand (50 windows)"),
          ("decline", "Decline (20 to 5)"), ("drop", "Drop (×0.5 at period 15)")]


def main() -> None:
    import argparse

    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None, help="read and write here instead of results/ (e.g. results/lostsales)")
    args = ap.parse_args()
    if args.results_dir:
        RESULTS = Path(args.results_dir) if Path(args.results_dir).is_absolute() else ROOT / args.results_dir
    df = load()
    panels = [(r, t) for r, t in PANELS if (df.regime == r).any()]
    ncols = 3 if len(panels) > 2 else len(panels)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 3.3 * nrows + 0.6), dpi=200, squeeze=False)
    for ax, (reg, title) in zip(axes.flat, panels):
        panel(ax, df, reg, title, label_points=False)
    for row in axes:
        row[0].set_ylabel("shifted demand, % of oracle", fontsize=8.5, color=INK)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"tradeoff.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote results/tradeoff.png and results/tradeoff.pdf")


if __name__ == "__main__":
    main()
