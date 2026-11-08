"""Stage 1 report: learning-curve figure, final-run summary and paper-ready sweep tables.

Usage (repo root, venv active)::

    python scripts/report_stage1.py

Reads
    runs/ppo/final/seed*/learning_curve.csv   (5 seeds x 1M steps)
    runs/sac/final/seed*/learning_curve.csv   (5 seeds x 300k steps)
    results/ppo_sweep.csv, results/sac_sweep.csv   (from scripts/sweep.py)

Writes, into results/
    stage1_learning_curves.png / .pdf   PPO vs SAC, % of oracle against training steps
    stage1_final.csv                     one row per (algorithm, seed): plateau score
    stage1_sweeps.tex                    two LaTeX tables (booktabs) for Overleaf

What the figure shows, and how to read it
-----------------------------------------
* Each coloured line is the mean over 5 training seeds of the learning curve
  (% of oracle on the 10 tuning seeds, measured every 20k steps).  The shaded
  band is the lowest-to-highest seed at each point, so it shows the full spread,
  not a statistical interval (confidence intervals belong to Stage 2).
* The two grey dashed lines are the (s,S) rule and "always order 20", scored on
  the SAME tuning seeds, so the RL lines and the reference lines are directly
  comparable.  The (s,S) line is the target; the constant-20 line is the
  learned-nothing floor.
* The y-axis starts at 50%: untrained networks score far below zero (SAC starts
  near -150%), which would squash the part of the plot worth reading.  Points
  below 50% are clipped at the bottom edge and the caption should say so.

"Plateau score" in stage1_final.csv is the mean over the last 100k steps of
each run, the same rule the sweep used to rank configurations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from invshift.evaluate import evaluate
from invshift.policies import ConstantPolicy, SSPolicy

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

# Validated categorical pair (dataviz reference palette, slots 1-2; CVD-safe).
COLORS = {"ppo": "#2a78d6", "sac": "#eb6834"}
LABELS = {"ppo": "PPO", "sac": "SAC"}
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"
PLATEAU_STEPS = 100_000


def load_curves(algo: str, tag: str = "final") -> pd.DataFrame:
    """All seeds' learning curves for one algorithm, stacked into one table."""
    frames = []
    for path in sorted((RUNS / algo / tag).glob("seed*/learning_curve.csv")):
        df = pd.read_csv(path)
        df["seed"] = int(path.parent.name.removeprefix("seed"))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no runs under {RUNS / algo / tag}; run the final training loop first")
    return pd.concat(frames, ignore_index=True)


def on_common_grid(curves: pd.DataFrame) -> pd.DataFrame:
    """Seeds log at slightly different step counts (the last point is wherever
    training stopped).  Snap each curve onto the shared 20k-step grid by linear
    interpolation so we can average across seeds point by point."""
    step = 20_000
    end = int(curves.groupby("seed")["timesteps"].max().min())
    grid = np.arange(0, end + 1, step)
    rows = []
    for seed, c in curves.groupby("seed"):
        y = np.interp(grid, c["timesteps"], c["pct_of_oracle_mean"])
        rows.append(pd.DataFrame({"timesteps": grid, "seed": seed, "pct": y}))
    return pd.concat(rows, ignore_index=True)


def reference_lines(tuning_seeds: list[int]) -> dict[str, float]:
    """(s,S) and constant-20 on the tuning seeds, so they sit on the same scale as the curves."""
    df = evaluate(
        {"(s,S) rule": lambda env, s: SSPolicy(env), "order 20 every period": lambda env, s: ConstantPolicy(env, 20.0)},
        regimes=["stationary"],
        seeds=tuning_seeds,
        verbose=False,
    )
    return df.groupby("policy")["pct_of_oracle"].mean().to_dict()


def plot(curves: dict[str, pd.DataFrame], refs: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)  # ~IEEE single-column-and-a-half; scales cleanly
    ymin = 50

    # Reference lines first, so the data draws on top.
    for name, value in refs.items():
        ax.axhline(value, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(1.005, value, f"{name} ({value:.1f}%)", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7.5, color=MUTED)

    for algo, c in curves.items():
        g = on_common_grid(c)
        stats = g.groupby("timesteps")["pct"].agg(["mean", "min", "max"]).reset_index()
        x = stats["timesteps"] / 1e3
        ax.fill_between(x, stats["min"].clip(lower=ymin), stats["max"].clip(lower=ymin),
                        color=COLORS[algo], alpha=0.18, lw=0, zorder=2)
        ax.plot(x, stats["mean"].clip(lower=ymin), color=COLORS[algo], lw=2, zorder=3,
                label=f"{LABELS[algo]} (mean of {g['seed'].nunique()} seeds)")
        # Direct label at the end of each line: identity never rests on colour alone.
        ax.text(x.iloc[-1], stats["mean"].iloc[-1] + 1.2, LABELS[algo], color=INK, fontsize=8,
                ha="right", va="bottom", fontweight="bold")

    ax.set_ylim(ymin, 95)
    ax.set_xlim(left=0)
    ax.set_xlabel("training steps (thousands)", color=INK, fontsize=9)
    ax.set_ylabel("profit, % of oracle", color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"stage1_learning_curves.{ext}", bbox_inches="tight")
    plt.close(fig)


def final_summary(curves: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for algo, c in curves.items():
        for seed, s in c.groupby("seed"):
            end = s["timesteps"].max()
            tail = s[s["timesteps"] >= end - PLATEAU_STEPS]
            rows.append({"algo": algo, "seed": seed, "timesteps": int(end),
                         "plateau_pct_of_oracle": round(tail["pct_of_oracle_mean"].mean(), 2),
                         "final_pct_of_oracle": round(s.sort_values("timesteps")["pct_of_oracle_mean"].iloc[-1], 2)})
    return pd.DataFrame(rows)


def sweep_table_tex(algo: str, chosen: str) -> str:
    """A booktabs table for one sweep; the configuration carried forward is marked with a dagger."""
    df = pd.read_csv(RESULTS / f"{algo}_sweep.csv")
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{{LABELS[algo]} hyper-parameter sweep on stationary demand. Mean and standard deviation over 3 seeds of profit as \% of the oracle, averaged over the last part of each run. $\dagger$ marks the configuration used for the final runs.}}",
        rf"\label{{tab:sweep-{algo}}}",
        r"\begin{tabular}{lrr}", r"\toprule", r"Configuration & Mean (\%) & Std \\", r"\midrule",
    ]
    for _, r in df.iterrows():
        name = r["config"].replace("_", r"\_") + (r"$^\dagger$" if r["config"] == chosen else "")
        lines.append(rf"{name} & {r['pct_of_oracle_lastk_mean']:.2f} & {r['pct_of_oracle_lastk_std']:.2f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    tuning_seeds = yaml.safe_load((ROOT / "configs" / "rl.yaml").read_text())["tuning_seeds"]

    curves = {algo: load_curves(algo) for algo in ("ppo", "sac")}
    refs = reference_lines(tuning_seeds)
    plot(curves, refs)

    summary = final_summary(curves)
    summary.to_csv(RESULTS / "stage1_final.csv", index=False)

    tex = sweep_table_tex("ppo", chosen="default") + "\n" + sweep_table_tex("sac", chosen="utd_1")
    (RESULTS / "stage1_sweeps.tex").write_text(tex)

    print("reference lines (tuning seeds):", {k: round(v, 1) for k, v in refs.items()})
    print("\nplateau score per algorithm (mean, std over seeds):")
    print(summary.groupby("algo")["plateau_pct_of_oracle"].agg(["mean", "std", "count"]).round(2))
    print(f"\nwrote results/stage1_learning_curves.png/.pdf, stage1_final.csv, stage1_sweeps.tex")


if __name__ == "__main__":
    main()
