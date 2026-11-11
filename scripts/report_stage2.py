"""Stage 2 report: confidence intervals, robustness drops and paired comparisons.

Usage (repo root, venv active)::

    python scripts/report_stage2.py              # reads results/stage2_scores.csv
    python scripts/report_stage2.py --reps 2000  # quicker, slightly noisier intervals

All intervals are 95% percentile-bootstrap intervals from ``invshift.stats``
(10,000 rounds by default): training runs and demand paths are resampled, and
comparisons are paired by demand path.  See that module's docstring.

Writes, into results/
    stage2_headline.csv / .tex     mean % of oracle [95% CI], policy x regime  (main paper table)
    stage2_iqm.csv / .tex          the same with the interquartile mean        (appendix)
    stage2_drop.csv                drop from stationary [95% CI], policy x shifted regime
    stage2_drop.png / .pdf         figure of those drops
    stage2_paired.csv / .tex       PPO-(s,S), SAC-(s,S), PPO-SAC per regime: difference and P(improvement)
    stage2_combined.csv / .tex     appendix: the benchmark's combined trend+seasonal+shock regime
    stage2_ablation_norm.csv / .tex  only if the normaliser-ablation policies are in the scores:
                                   each variant minus its base model, paired, per regime
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from invshift.stats import Estimate, drop, interval, iqm, mean_score, paired_difference, score_matrix

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Display names, in table order.  Informed rules are a diagnostic, shown below a rule.
MAIN = {"ppo": "PPO", "sac": "SAC", "residual5": "Hybrid (s,S)+PPO", "ppo_hist5": "PPO + demand history",
        "sS_blind": "(s,S)", "capped_bs": "Capped base-stock", "base_stock_blind": "Base-stock", "order20": "Order 20"}
# Hybrid bound sensitivity (Stage 3): main result is the +/-5 bound fixed in advance; wider bounds shown separately.
SENSITIVITY = {"residual10": "Hybrid, bound 10", "residual20": "Hybrid, bound 20"}
# Stage 4: the same policies trained on randomised demand (wrappers.py :: DemandRandomization).
# "matched" trains on the test-strength shifts: an in-distribution reference, not a robustness result.
DR = {"ppo_dr": "PPO, randomised training", "ppo_hist5_dr": "PPO + history, randomised training",
      "residual5_dr": "Hybrid, randomised training",
      "ppo_dr_matched": "PPO, test-strength training (reference)"}
DR_PAIRS = [("ppo_dr", "ppo"), ("ppo_dr", "sS_blind"), ("residual5_dr", "residual5"), ("residual5_dr", "sS_blind"),
            ("ppo_dr_matched", "ppo_dr")]
# Stage 4b (history + randomised training), kept in its own table so neither gets too wide.
DR_HIST_PAIRS = [("ppo_hist5_dr", "ppo_dr"), ("ppo_hist5_dr", "ppo_hist5"), ("ppo_hist5_dr", "sS_blind")]
# Stage 3 control and check: (s,S) + k extra units per link per period (no learning), and the
# hybrid evaluated with its training-time exploration noise switched on.
OFFSET_KS = (1, 2, 3, 4, 5, 10, 20, 30)
CONTROL = {**{f"sS_plus{k}": f"(s,S) + {k} units" for k in OFFSET_KS},
           "residual5_stoch": "Hybrid, with exploration noise"}
SHORT = {"ppo": "PPO", "sac": "SAC", "residual5": "Hybrid", "ppo_hist5": "PPO+hist", "sS_blind": "(s,S)",
         "base_stock_blind": "Base-stock", "order20": "Order 20", "residual10": "Hybrid-10", "residual20": "Hybrid-20",
         **{f"sS_plus{k}": f"(s,S)+{k}" for k in (1, 2, 3, 4, 5, 10, 20, 30)}, "residual5_stoch": "Hybrid-noisy",
         "ppo_dr": "PPO-DR", "ppo_hist5_dr": "PPO+hist-DR", "capped_bs": "Capped-BS", "residual5_dr": "Hybrid-DR", "ppo_dr_matched": "PPO-matched"}
INFORMED = {"sS_informed": "(s,S), true mean", "base_stock_informed": "Base-stock, true mean"}
REGIME_NAMES = {"stationary": "Stationary", "trend": "Trend", "seasonal": "Seasonal", "shock": "Shock",
                "heavy_tailed": "Heavy-tailed", "long_horizon": "Long horizon",
                "trend_seasonal_shock": "Trend+seasonal+shock", "decline": "Decline", "drop": "Drop", "m5": "M5 (real)"}
PAIRS = [("ppo", "sS_blind"), ("sac", "sS_blind"), ("ppo", "sac")]
STAGE3_PAIRS = [("residual5", "sS_blind"), ("residual5", "ppo"), ("ppo_hist5", "ppo")]
# Control comparison.  (s,S)+3 is the pre-specified match: the hybrid's average correction on
# stationary demand is +3.4 units per link per period, rounded to the nearest whole offset.
# Lost sales: every learned policy against the tuned lost-sales heuristic, and that heuristic against (s,S).
CAPPED_PAIRS = [("ppo", "capped_bs"), ("sac", "capped_bs"), ("residual5", "capped_bs"), ("ppo_dr", "capped_bs"),
                ("residual5_dr", "capped_bs"), ("ppo_hist5_dr", "capped_bs"), ("capped_bs", "sS_blind")]
CONTROL_PAIRS = [("residual5", "sS_plus3"), ("residual5_stoch", "residual5")]

# Normaliser ablation: (variant, base model it is compared with, display name).
ABLATIONS = [("ppo_fixed", "ppo", "PPO, fixed-scale inputs"),
             ("ppo_noclip", "ppo", "PPO, no input clipping"),
             ("sac_noclip", "sac", "SAC, no input clipping")]

# Figure: validated categorical slots 1-4 (dataviz reference palette) + distinct markers,
# so identity never rests on colour alone.
FIG_POLICIES = {"ppo": ("#2a78d6", "o"), "sac": ("#eb6834", "s"), "residual5": ("#e87ba4", "v"),
                "sS_blind": ("#1baf7a", "D"), "base_stock_blind": ("#eda100", "^")}
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"


def present(df: pd.DataFrame, names: dict) -> dict:
    """The subset of ``names`` that has rows in the scores (Stage 3 policies may be absent)."""
    have = set(df["policy"].unique())
    return {k: v for k, v in names.items() if k in have}


def periods_note(df: pd.DataFrame) -> str:
    """Sentence for captions stating the episode length the scores were computed on."""
    if "periods" not in df.columns:
        return "Episodes last 30 periods."
    main = int(df.loc[df.regime != "long_horizon", "periods"].mode().iloc[0])
    return f"Episodes last {main} periods (100 for the long-horizon regime)."


def tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def estimate_table(df, policies: dict, regimes: list[str], stat, reps: int) -> pd.DataFrame:
    rows = []
    for pol in policies:
        for reg in regimes:
            try:
                m = score_matrix(df, pol, reg)
            except KeyError:  # e.g. the "true mean" rules are not run on M5
                continue
            e = interval(m, stat=stat, reps=reps)
            rows.append({"policy": pol, "regime": reg, "value": e.value, "lo": e.lo, "hi": e.hi, "n_runs": m.shape[0]})
    return pd.DataFrame(rows)


def to_tex_grid(tab: pd.DataFrame, regimes: list[str], caption: str, label: str, wide: bool = True) -> str:
    """policy rows x regime columns, each cell 'value [lo, hi]'; informed rules after a rule."""
    env = "table*" if wide else "table"
    cols = "l" + "c" * len(regimes)
    head = " & ".join(["Policy"] + [REGIME_NAMES[r] for r in regimes]) + r" \\"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule"]

    def block(names: dict):
        for pol, name in names.items():
            sub = tab[tab.policy == pol].set_index("regime")
            if sub.empty:
                continue
            cells = [f"{sub.loc[r, 'value']:.1f} [{sub.loc[r, 'lo']:.1f}, {sub.loc[r, 'hi']:.1f}]" if r in sub.index else "--"
                     for r in regimes]
            lines.append(" & ".join([tex_escape(name)] + cells) + r" \\")

    block(MAIN)
    for extra in (DR, SENSITIVITY, CONTROL, INFORMED):
        if tab.policy.isin(extra.keys()).any():
            lines.append(r"\midrule")
            block(extra)
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
    return "\n".join(lines)


def drop_table(df, regimes: list[str], reps: int) -> pd.DataFrame:
    rows = []
    for pol in list(present(df, {**MAIN, **DR, **SENSITIVITY, **CONTROL, **INFORMED})):
        base = score_matrix(df, pol, "stationary")
        for reg in regimes:
            if reg == "stationary" or not ((df.policy == pol) & (df.regime == reg)).any():
                continue
            e = drop(score_matrix(df, pol, reg), base, reps=reps)
            rows.append({"policy": pol, "regime": reg, "drop": e.value, "lo": e.lo, "hi": e.hi})
    return pd.DataFrame(rows)


def paired_table(df, regimes: list[str], reps: int, pairs=PAIRS) -> pd.DataFrame:
    have = set(df["policy"].unique())
    pairs = [(a, b) for a, b in pairs if a in have and b in have]
    rows = []
    for reg in regimes:
        for a, b in pairs:
            d, p = paired_difference(score_matrix(df, a, reg), score_matrix(df, b, reg), reps=reps)
            rows.append({"regime": reg, "a": a, "b": b, "diff": d.value, "diff_lo": d.lo, "diff_hi": d.hi,
                         "p_improve": p.value, "p_lo": p.lo, "p_hi": p.hi})
    return pd.DataFrame(rows)


def paired_tex(tab: pd.DataFrame, regimes: list[str], label: str = "tab:paired") -> str:
    pairs = list(dict.fromkeys(zip(tab["a"], tab["b"])))
    head = " & ".join(["Regime"] + [f"{SHORT[a]} $-$ {SHORT[b]}" for a, b in pairs]) + r" \\"
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
             r"\caption{Paired comparisons on the same demand paths. Each cell: difference in profit as \% of the oracle [95\% CI]; below it, the probability that a random run of the first policy beats the second on the same path [95\% CI]. An interval that excludes 0 (difference) or 0.5 (probability) indicates a reliable difference.}",
             rf"\label{{{label}}}", r"\begin{tabular}{l" + "c" * len(pairs) + "}", r"\toprule", head, r"\midrule"]
    for reg in regimes:
        sub = tab[tab.regime == reg]
        d = [f"{r.diff:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}]" for r in sub.itertuples()]
        p = [f"$P$={r.p_improve:.2f} [{r.p_lo:.2f}, {r.p_hi:.2f}]" for r in sub.itertuples()]
        lines.append(" & ".join([REGIME_NAMES[reg]] + d) + r" \\")
        lines.append(" & ".join([""] + p) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def plot_drops(tab: pd.DataFrame, regimes: list[str]) -> None:
    shifted = [r for r in regimes if r != "stationary"]
    pols = [p for p in FIG_POLICIES if (tab.policy == p).any()]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    gap = 0.17
    for i, pol in enumerate(pols):
        color, marker = FIG_POLICIES[pol]
        sub = tab[tab.policy == pol].set_index("regime").reindex(shifted)
        y = np.arange(len(shifted)) + (i - (len(pols) - 1) / 2) * gap
        ax.hlines(y, sub["lo"], sub["hi"], color=color, lw=2, zorder=2)
        ax.scatter(sub["drop"], y, color=color, marker=marker, s=34, zorder=3, edgecolor="white", linewidth=1.2,
                   label=SHORT[pol])
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.set_yticks(np.arange(len(shifted)), [REGIME_NAMES[r] for r in shifted], fontsize=8.5, color=INK)
    ax.invert_yaxis()  # first regime on top
    ax.set_xlabel("change from stationary, points of % of oracle (95% CI)", fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK, ncol=len(pols), bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"stage2_drop.{ext}", bbox_inches="tight")
    plt.close(fig)


# Learned policies checked against the safety-stock reference line (criterion fixed 2026-11-11).
DOMINANCE_POLICIES = ["ppo", "sac", "residual5", "ppo_dr", "residual5_dr", "ppo_hist5", "ppo_hist5_dr", "ppo_fixed"]


def dominance(head: pd.DataFrame, regimes: list[str]) -> pd.DataFrame:
    """Is a learned policy dominated by some (s,S) + k, k in {0,1,2,3,4,5,10,20,30}?

    Dominated on a shifted regime = some member of the family scores at least as high on
    stationary demand AND on that regime (mean % of oracle).  "Not dominated" only means no
    single offset beats it on both; the "why" column says what kind of case it is.
    """
    fam = ["sS_blind"] + [f"sS_plus{k}" for k in OFFSET_KS]
    val = head.set_index(["policy", "regime"])["value"]
    rows = []
    for pol in DOMINANCE_POLICIES:
        if (pol, "stationary") not in val.index:
            continue
        x = val[(pol, "stationary")]
        for reg in regimes:
            if reg == "stationary" or (pol, reg) not in val.index:
                continue
            y = val[(pol, reg)]
            by = [k for k in fam if (k, reg) in val.index and val[(k, "stationary")] >= x and val[(k, reg)] >= y]
            sS_x, sS_y = val[("sS_blind", "stationary")], val[("sS_blind", reg)]
            if by:
                why = ""
            elif x > max(val[(k, "stationary")] for k in fam) and y < sS_y:
                why = "only because its stationary score is above every offset; worse than (s,S) on this regime"
            else:
                why = "no offset beats it on both"
            rows.append({"policy": pol, "regime": reg, "stationary": round(x, 1), "shifted": round(y, 1),
                         "dominated_by": (by[0].replace("sS_blind", "(s,S)").replace("sS_plus", "(s,S)+") if by else ""),
                         "note": why})
    return pd.DataFrame(rows)


def deviation_summary(dev: pd.DataFrame, regimes: list[str], reps: int) -> pd.DataFrame:
    """Per hybrid policy and regime: mean |correction| with a bootstrap CI (same nested scheme
    as the scores: training runs, then demand paths) and the share of periods at the bound."""
    rows = []
    for pol in dev["policy"].unique():
        for reg in regimes:
            sub = dev[(dev.policy == pol) & (dev.regime == reg)]
            m = sub.pivot(index="train_seed", columns="eval_seed", values="mean_abs_residual").to_numpy()
            e = interval(m, reps=reps)
            rows.append({"policy": pol, "regime": reg, "bound": sub["bound"].iloc[0], "mean_abs": e.value, "lo": e.lo,
                         "hi": e.hi, "at_bound": sub["share_at_bound"].mean(), "mean_signed": sub["mean_residual"].mean()})
    return pd.DataFrame(rows)


def deviation_tex(dev: pd.DataFrame, regimes: list[str]) -> str:
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
             r"\caption{How far the learned correction moved the (s,S) orders. Each cell: mean absolute correction in units per link per period [95\% CI]; below it, the share of periods in which the correction sat at its bound. Mean demand is 20 units per period.}",
             r"\label{tab:deviation}", r"\begin{tabular}{l" + "c" * len(regimes) + "}", r"\toprule",
             " & ".join(["Hybrid"] + [REGIME_NAMES[r] for r in regimes]) + r" \\", r"\midrule"]
    for pol in dev["policy"].unique():
        sub = dev[dev.policy == pol].set_index("regime").reindex(regimes)
        name = f"bound $\\pm${int(sub['bound'].iloc[0])}"
        lines.append(" & ".join([name] + [f"{r.mean_abs:.2f} [{r.lo:.2f}, {r.hi:.2f}]" for r in sub.itertuples()]) + r" \\")
        lines.append(" & ".join([""] + [f"{100 * r.at_bound:.0f}\\% at bound" for r in sub.itertuples()]) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    global RESULTS  # --results-dir redirects every output below
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(RESULTS / "stage2_scores.csv"))
    ap.add_argument("--reps", type=int, default=10_000)
    ap.add_argument("--results-dir", default=None,
                    help="where to write tables and figures (default results/); e.g. results/lostsales")
    args = ap.parse_args()

    if args.results_dir:
        RESULTS = Path(args.results_dir) if Path(args.results_dir).is_absolute() else ROOT / args.results_dir
        RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.scores)
    regimes = list(yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())["test_regimes"])
    all_pols = present(df, {**MAIN, **DR, **SENSITIVITY, **CONTROL, **INFORMED})

    head = estimate_table(df, all_pols, regimes, mean_score, args.reps)
    head.to_csv(RESULTS / "stage2_headline.csv", index=False)
    first, second = regimes[:6], regimes[6:]  # the second table holds the falling regimes and M5
    tex = to_tex_grid(
        head, first,
        r"Profit as \% of the oracle on each demand regime: mean over 5 training runs (RL) and 10 demand paths [95\% bootstrap CI]. " + periods_note(df) + r" Policies were trained or tuned on stationary demand unless marked as randomised training. The rules marked ``true mean'' are told the real demand mean and are shown only for reference.",
        "tab:headline")
    if second:
        tex += "\n" + to_tex_grid(
            head, second,
            r"As Table~\ref{tab:headline}, for the falling-demand regimes and 50 real Walmart demand windows (M5), each 60 days, chosen and scaled by a rule fixed before any result was seen. On M5 each window is one demand path; the ``true mean'' rules are omitted there because the mean of a replayed series is its future demand.",
            "tab:headline-b")
    (RESULTS / "stage2_headline.tex").write_text(tex)

    iq = estimate_table(df, all_pols, regimes, iqm, args.reps)
    iq.to_csv(RESULTS / "stage2_iqm.csv", index=False)
    (RESULTS / "stage2_iqm.tex").write_text(
        to_tex_grid(iq, regimes[:6], r"As Table~\ref{tab:headline}, with the interquartile mean (top and bottom 25\% of scores removed) in place of the mean.", "tab:iqm")
        + ("\n" + to_tex_grid(iq, regimes[6:], r"Interquartile mean for the falling-demand regimes and M5.", "tab:iqm-b") if regimes[6:] else ""))

    dominance(head, regimes).to_csv(RESULTS / "dominance.csv", index=False)

    drops = drop_table(df, regimes, args.reps)
    drops.to_csv(RESULTS / "stage2_drop.csv", index=False)
    plot_drops(drops, regimes)

    pairs = paired_table(df, regimes, args.reps)
    pairs.to_csv(RESULTS / "stage2_paired.csv", index=False)
    (RESULTS / "stage2_paired.tex").write_text(paired_tex(pairs, regimes))
    pairs3 = paired_table(df, regimes, args.reps, pairs=STAGE3_PAIRS)
    if not pairs3.empty:
        pairs3.to_csv(RESULTS / "stage3_paired.csv", index=False)
        (RESULTS / "stage3_paired.tex").write_text(paired_tex(pairs3, regimes, label="tab:paired-stage3"))
        pairs = pd.concat([pairs, pairs3], ignore_index=True)  # for the console summary
    pairs_dr = paired_table(df, regimes, args.reps, pairs=DR_PAIRS)
    pairs_dh = paired_table(df, regimes, args.reps, pairs=DR_HIST_PAIRS)
    if not pairs_dh.empty:
        pairs_dh.to_csv(RESULTS / "stage4b_paired.csv", index=False)
        (RESULTS / "stage4b_paired.tex").write_text(paired_tex(pairs_dh, regimes, label="tab:paired-dr-hist"))
    if not pairs_dr.empty:
        pairs_dr.to_csv(RESULTS / "stage4_paired.csv", index=False)
        (RESULTS / "stage4_paired.tex").write_text(paired_tex(pairs_dr, regimes, label="tab:paired-dr"))
        pairs = pd.concat([pairs, pairs_dr, pairs_dh], ignore_index=True)
        dr_rows = head[head.policy.isin(["ppo", "ppo_hist5", "residual5", "sS_blind", *DR])]
        print("randomised training: mean % of oracle\n")
        print(dr_rows.pivot(index="policy", columns="regime", values="value").reindex(columns=regimes).round(1).to_string())
        print()
    if (df.policy == "capped_bs").any():
        pairs_cb = paired_table(df, regimes, args.reps, pairs=CAPPED_PAIRS)
        pairs_cb.to_csv(RESULTS / "capped_paired.csv", index=False)
        half = len(CAPPED_PAIRS) // 2 + 1
        cb1 = pairs_cb[pairs_cb.apply(lambda r: (r.a, r.b) in CAPPED_PAIRS[:half], axis=1)]
        cb2 = pairs_cb[pairs_cb.apply(lambda r: (r.a, r.b) in CAPPED_PAIRS[half:], axis=1)]
        (RESULTS / "capped_paired.tex").write_text(paired_tex(cb1, regimes, label="tab:capped-a") + "\n"
                                                   + paired_tex(cb2, regimes, label="tab:capped-b"))
        pairs = pd.concat([pairs, pairs_cb], ignore_index=True)
    pairs_c = paired_table(df, regimes, args.reps, pairs=CONTROL_PAIRS)
    if not pairs_c.empty:
        pairs_c.to_csv(RESULTS / "stage3_control_paired.csv", index=False)
        (RESULTS / "stage3_control_paired.tex").write_text(paired_tex(pairs_c, regimes, label="tab:control"))
        pairs = pd.concat([pairs, pairs_c], ignore_index=True)
        ctrl = head[head.policy.isin(["sS_blind", "residual5", "residual5_stoch", *[f"sS_plus{k}" for k in OFFSET_KS]])]
        print("control: (s,S) + k units vs the hybrid, mean % of oracle\n")
        print(ctrl.pivot(index="policy", columns="regime", values="value").reindex(columns=regimes).round(1).to_string())
        print()

    dev_path = Path(args.scores).with_name("stage3_deviation.csv")
    if dev_path.exists():
        dev = deviation_summary(pd.read_csv(dev_path), regimes, args.reps)
        dev.to_csv(RESULTS / "stage3_deviation_summary.csv", index=False)
        (RESULTS / "stage3_deviation.tex").write_text(deviation_tex(dev, regimes))
        print("hybrid: mean |correction| to (s,S), units per link per period [95% CI]; share of periods at the bound\n")
        for r in dev.itertuples():
            print(f"  {SHORT.get(r.policy, r.policy):<10} {r.regime:<13} {r.mean_abs:5.2f} [{r.lo:5.2f}, {r.hi:5.2f}]   at bound {100 * r.at_bound:4.1f}%")
        print()

    if (df.regime == "trend_seasonal_shock").any():
        comb = estimate_table(df, all_pols, ["trend_seasonal_shock"], mean_score, args.reps)
        comb.to_csv(RESULTS / "stage2_combined.csv", index=False)
        (RESULTS / "stage2_combined.tex").write_text(to_tex_grid(
            comb, ["trend_seasonal_shock"],
            r"Appendix: the benchmark's combined regime (trend, seasonal swing and shock together), mean [95\% CI].",
            "tab:combined", wide=False))

    abl_present = [a for a in ABLATIONS if (df.policy == a[0]).any()]
    if abl_present:
        rows = []
        for var, base, name in abl_present:
            for reg in regimes:
                d, p = paired_difference(score_matrix(df, var, reg), score_matrix(df, base, reg), reps=args.reps)
                v = interval(score_matrix(df, var, reg), reps=args.reps)
                rows.append({"variant": var, "base": base, "name": name, "regime": reg, "score": v.value,
                             "score_lo": v.lo, "score_hi": v.hi, "diff": d.value, "diff_lo": d.lo, "diff_hi": d.hi,
                             "p_improve": p.value})
        abl = pd.DataFrame(rows)
        abl.to_csv(RESULTS / "stage2_ablation_norm.csv", index=False)
        lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
                 r"\caption{Input-normalisation ablation. Each cell: the variant's profit as \% of the oracle, and below it the paired difference from the default model of the same algorithm [95\% CI].}",
                 r"\label{tab:ablation-norm}", r"\begin{tabular}{l" + "c" * len(regimes) + "}", r"\toprule",
                 " & ".join(["Variant"] + [REGIME_NAMES[r] for r in regimes]) + r" \\", r"\midrule"]
        for var, base, name in abl_present:
            sub = abl[abl.variant == var].set_index("regime").reindex(regimes)
            lines.append(" & ".join([tex_escape(name)] + [f"{x:.1f}" for x in sub.score]) + r" \\")
            lines.append(" & ".join([""] + [f"{r.diff:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}]" for r in sub.itertuples()]) + r" \\[2pt]")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
        (RESULTS / "stage2_ablation_norm.tex").write_text("\n".join(lines))
        print("normaliser ablation: variant score, and variant minus default model (points) [95% CI]\n")
        for r in abl.itertuples():
            print(f"  {r.name:<26} {r.regime:<13} {r.score:5.1f}   {r.diff:+5.1f} [{r.diff_lo:+5.1f}, {r.diff_hi:+5.1f}]")
        print()

    # Console summary: the headline table and the paired comparisons, compact.
    show = head[head.policy.isin(present(df, MAIN))].copy()
    show["cell"] = [Estimate(v, l, h).fmt() for v, l, h in zip(show.value, show.lo, show.hi)]
    print("mean % of oracle [95% CI]\n")
    print(show.pivot(index="policy", columns="regime", values="cell").reindex(index=list(present(df, MAIN)), columns=regimes).to_string())
    print("\npaired differences (points) and P(improvement)\n")
    for r in pairs.itertuples():
        print(f"  {r.regime:<13} {SHORT[r.a]:>11} - {SHORT[r.b]:<9} {r.diff:+5.1f} [{r.diff_lo:+5.1f}, {r.diff_hi:+5.1f}]"
              f"   P={r.p_improve:.2f} [{r.p_lo:.2f}, {r.p_hi:.2f}]")
    print(f"\nwrote tables and figures to {RESULTS}")


if __name__ == "__main__":
    main()
