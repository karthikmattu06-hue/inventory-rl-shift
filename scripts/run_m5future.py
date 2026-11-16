"""Option B: score every policy on M5-future (50 later, held-out real windows) and answer the B question.

Usage (repo root, venv active, after training and scripts/tune_heuristics_m5.py)::

    python scripts/run_m5future.py                                                   # backlog
    python scripts/run_m5future.py --exp-config configs/experiment_lostsales.yaml \\
        --models-file configs/m5train_models_ls.yaml                                 # lost sales

The question (claude/design-review-m5-training-2026-11-11.md, fixed before any
run): does an RL policy trained on earlier M5 history beat the heuristic tuned
on the same history, on later M5 demand it never saw?

PRIMARY result, per cost structure: for each of the four M5-trained RL policies,
the paired difference (RL - tuned heuristic) on the 50 M5-future windows.  The
tuned heuristic is the "primary" family in configs/m5_heuristics.yaml (the one
that scored higher on the training windows).  "Beats" = the 95% interval is
entirely above zero.  Because there are four tries, a Bonferroni-corrected
98.75% interval is reported next to it; a win that survives only the 95%
interval is reported as weak.

SECONDARY (labelled so in the paper):
  * M5-trained vs synthetic-trained version of the same algorithm;
  * the tuned heuristic vs its stationary-tuned version (what re-tuning buys);
  * each M5-trained policy vs the tuned heuristic within level, rising and
    falling windows (last 20 days vs first 20 days, 20% thresholds;
    exploratory, as for the M5 subgroups before).

Option B2 (``--b2``, claude/design-review-b2-tuning-2026-11-12.md): RL and
heuristic settings were chosen on the B2 validation period.  Reads
configs/m5_heuristics_b2.yaml, writes results/m5train_b2/<cost>.  Its primary
analysis drops near-empty test windows (oracle profit below 10% of the median
oracle profit; the rule was fixed before B2 and learned from B, where windows
31 and 34 made % of oracle meaningless).  The all-window version is reported
too, and every policy's profit ratio (total profit / total oracle profit) is
in summary.csv.  If the models file names a policy "<name>_B" (the option-B
run of the same family), "b2_vs_b" rows show what tuning bought.

The old M5 test set (data/m5_windows.csv) is NOT used here: it was drawn from
all dates, so part of it lies inside the new training period.

Writes, under --out (default results/m5train/<backlog|lostsales>):
  scores.csv   one row per (policy, training run, window)
  summary.csv  mean % of oracle with 95% interval per policy
  paired.csv   every comparison above;  paired.tex  the primary table
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift import stats
from invshift.envs import m5_windows
from invshift.evaluate import evaluate
from invshift.policies.capped import CappedBaseStockPolicy
from invshift.policies.classical import SSPolicy
from invshift.policies.control import OffsetSSPolicy
from invshift.policies.rl import load_rl_policy

ROOT = Path(__file__).resolve().parents[1]
RL_M5 = ["ppo_m5", "sac_m5", "residual5_m5", "ppo_hist5_m5"]
# M5-trained policy -> its synthetic-trained counterpart, per cost structure.  Lost sales has no
# plain PPO-with-history run, so its history policy is compared with the randomised-demand one.
SYNTHETIC = {"backlog": {"ppo_m5": "ppo", "sac_m5": "sac", "residual5_m5": "residual5", "ppo_hist5_m5": "ppo_hist5"},
             "lostsales": {"ppo_m5": "ppo", "sac_m5": "sac", "residual5_m5": "residual5", "ppo_hist5_m5": "ppo_hist5_dr"}}
# B2 names the hybrid by family, since its selected bound may not be 5.
RL_M5_B2 = ["ppo_m5", "sac_m5", "hybrid_m5", "ppo_hist5_m5"]
for _c in SYNTHETIC.values():
    _c["hybrid_m5"] = "residual5"
N_PRIMARY = len(RL_M5)


def heuristics(cost: str, backlog: bool, file: str = "m5_heuristics.yaml") -> tuple[dict, str, str]:
    """Classical policies to score, the primary tuned heuristic's name and its stationary-tuned version."""
    tuned = yaml.safe_load((ROOT / "configs" / file).read_text())[cost]
    ss, cb = tuned["sS"], tuned["capped"]
    cap = float("inf") if cb["cap"] is None else cb["cap"]
    pols = {
        "sS_blind": lambda e, s: SSPolicy(e, blind=True),
        **{f"sS_plus{k}": (lambda e, s, k=k: OffsetSSPolicy(e, k)) for k in (1, 2, 3, 5, 10)},
        "sS_m5": lambda e, s: OffsetSSPolicy(e, ss["offset"], service_level=ss["service_level"]),
        "capped_m5": lambda e, s: CappedBaseStockPolicy(e, level=cb["level"], cap=cap),
    }
    if not backlog:  # stationary-tuned capped base-stock exists only for lost sales (scripts/tune_capped.py)
        st = yaml.safe_load((ROOT / "configs" / "capped_basestock.yaml").read_text())
        pols["capped_bs"] = lambda e, s: CappedBaseStockPolicy(
            e, level=st["level"], cap=float("inf") if st["cap"] is None else st["cap"])
    primary = "sS_m5" if tuned["primary"] == "sS" else "capped_m5"
    untuned = "sS_blind" if primary == "sS_m5" else ("capped_bs" if not backlog else None)
    return pols, primary, untuned


def score(name: str, factory, train_seed, backlog: bool, n: int, tset: str = "m5future") -> pd.DataFrame:
    parts = []
    for k in range(n):  # window k is replayed exactly; eval_seed = k makes column k the same window for everyone
        d = evaluate({name: factory}, regimes=[f"{tset}:{k}"], seeds=[k], backlog=backlog, verbose=False)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["regime"], d["eval_seed"], d["train_seed"] = "m5future", d["seed"], train_seed
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--models-file", default=None, help="default: configs/m5train_models.yaml (B) or b2_models.yaml (B2)")
    ap.add_argument("--test-set", default="m5future", choices=["m5future", "m5future2"],
                    help="m5future = the 50 test windows; m5future2 = the 200-window extension (2026-11-16)")
    ap.add_argument("--b2", action="store_true", help="option B2: B2-tuned heuristics, near-empty rule, results/m5train_b2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--windows", type=int, default=None, help="score only the first N windows (quick check)")
    ap.add_argument("--reps", type=int, default=stats.DEFAULT_REPS)
    args = ap.parse_args()

    backlog = bool(yaml.safe_load(Path(args.exp_config).read_text())["backlog"])
    cost = "backlog" if backlog else "lostsales"
    sub = cost if args.test_set == "m5future" else f"{cost}_future2"
    out = Path(args.out) if args.out else ROOT / "results" / ("m5train_b2" if args.b2 else "m5train") / sub
    out.mkdir(parents=True, exist_ok=True)
    n = args.windows or len(m5_windows(args.test_set))
    models_file = args.models_file or str(ROOT / "configs" / ("b2_models.yaml" if args.b2 else "m5train_models.yaml"))

    classical, primary, untuned = heuristics(cost, backlog, "m5_heuristics_b2.yaml" if args.b2 else "m5_heuristics.yaml")
    rows = [score(k, f, None, backlog, n, args.test_set) for k, f in classical.items()]
    models = yaml.safe_load(Path(models_file).read_text())
    for name, spec in models.items():
        folder, _, flag = str(spec).partition(":")   # "runs/ppo/x:best" = best-validation checkpoint (2026-11-16)
        if flag not in ("", "best"):
            raise ValueError(f"unknown option {flag!r} for {name}")
        runs = sorted((ROOT / folder).glob("seed*/run.json"))
        if not runs:
            print(f"skip {name}: no finished runs under {folder}")
            continue
        for rj in runs:
            rows.append(score(name, load_rl_policy(rj.parent, checkpoint="best" if flag else "final"),
                              int(rj.parent.name.removeprefix("seed")), backlog, n,
                              args.test_set))
        print(f"scored {name} ({len(runs)} runs)")
    df_all = pd.concat(rows, ignore_index=True)
    df_all.to_csv(out / "scores.csv", index=False)
    have = set(df_all.policy)

    # B2 near-empty rule: depends only on the oracle's profit per window, never on any policy's result.
    oracle = df_all.groupby("eval_seed").oracle_profit.first().sort_index()
    kept = oracle.index[oracle >= 0.1 * oracle.median()].to_numpy() if args.b2 else oracle.index.to_numpy()
    if args.b2:
        print(f"near-empty rule drops windows {sorted(set(oracle.index) - set(kept))}")
    df = df_all[df_all.eval_seed.isin(kept)]

    summ = []
    for pol in sorted(have):
        e = stats.interval(stats.score_matrix(df, pol, "m5future"), reps=args.reps)
        sub = df_all[df_all.policy == pol]
        summ.append({"policy": pol, "value": e.value, "lo": e.lo, "hi": e.hi,
                     "profit_ratio_all": 100 * sub.profit.sum() / sub.oracle_profit.sum()})
    summ = pd.DataFrame(summ).sort_values("value", ascending=False)
    summ.to_csv(out / "summary.csv", index=False)

    meta = pd.read_csv(ROOT / "data" / ("m5_future.csv" if args.test_set == "m5future" else "m5_future2.csv")).iloc[:n].set_index("window").loc[kept]
    group = np.where(meta.last20_vs_first20 > 1.2, "rising", np.where(meta.last20_vs_first20 < 1 / 1.2, "falling", "level"))

    def pair(a: str, b: str, kind: str, cols=None, label="all", data=None) -> dict | None:
        if a not in have or b not in have:
            return None
        data = df if data is None else data
        A, B = stats.score_matrix(data, a, "m5future"), stats.score_matrix(data, b, "m5future")
        if cols is not None:
            A, B = A[:, cols], B[:, cols]
        d, p = stats.paired_difference(A, B, reps=args.reps)
        row = {"kind": kind, "windows": label, "n_windows": A.shape[1], "a": a, "b": b,
               "diff": d.value, "lo": d.lo, "hi": d.hi, "prob_improvement": p.value}
        if kind.startswith("primary"):
            dc, _ = stats.paired_difference(A, B, reps=args.reps, level=1 - 0.05 / N_PRIMARY)
            row.update(lo_bonf=dc.lo, hi_bonf=dc.hi,
                       verdict="beats" if dc.lo > 0 else ("beats (95% only)" if d.lo > 0 else
                                                          ("loses" if d.hi < 0 else "tie")))
        return row

    rl = RL_M5_B2 if args.b2 else RL_M5
    pairs = [pair(x, primary, "primary") for x in rl]
    if args.b2:  # the same comparison on all windows, near-empty ones included (secondary for B2)
        pairs += [pair(x, primary, "primary, all windows", label="all incl. near-empty", data=df_all) for x in rl]
        pairs += [pair(x, f"{x}_B", "b2_vs_b") for x in rl]
    pairs += [pair(x, SYNTHETIC[cost][x], "m5_vs_synthetic") for x in rl]
    if untuned:
        pairs.append(pair(primary, untuned, "retuning"))
    other = "capped_m5" if primary == "sS_m5" else "sS_m5"
    pairs.append(pair(other, primary, "other_heuristic"))
    for g in ("level", "rising", "falling"):
        cols = np.flatnonzero(group == g)
        if len(cols) >= 2:
            pairs += [pair(x, primary, "subgroup (exploratory)", cols, g) for x in rl]
    pairs = pd.DataFrame([p for p in pairs if p])
    pairs.to_csv(out / "paired.csv", index=False)

    prim = pairs[pairs.kind == "primary"]
    if not prim.empty:
        lines = [r"\begin{tabular}{lrrrl}", r"\toprule",
                 rf"RL policy (trained on M5 history) & $\Delta$ vs tuned heuristic & 95\% CI & 98.75\% CI & verdict \\",
                 r"\midrule"]
        for r in prim.itertuples():
            name = r.a.replace("_", "\\_")  # LaTeX-escaped; kept out of the f-string for Python < 3.12
            lines.append(rf"{name} & {r.diff:+.1f} & [{r.lo:+.1f}, {r.hi:+.1f}] & "
                         rf"[{r.lo_bonf:+.1f}, {r.hi_bonf:+.1f}] & {r.verdict} \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / "paired.tex").write_text("\n".join(lines) + "\n")

    pd.set_option("display.width", 160)
    print(f"\n[{cost}] M5-future, {n} windows. Primary heuristic: {primary}\n")
    print(summ.round(1).to_string(index=False))
    print("\n" + pairs.round(2).drop(columns=[c for c in ("lo_bonf", "hi_bonf") if c not in pairs]).to_string(index=False))
    print(f"\nwrote {out}/scores.csv, summary.csv, paired.csv, paired.tex")


if __name__ == "__main__":
    main()
