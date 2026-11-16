"""Test-set extension (claude/design-review-test-extension-2026-11-16.md): the 200 new windows
alone, the 250 windows together, and a category breakdown.

Usage (repo root, after run_m5future.py has scored both test sets)::

    python scripts/combine_m5_tests.py

For each option (B, B2) and cost structure it reads
    results/<m5train|m5train_b2>/<cost>/scores.csv           the 50 M5-future windows
    results/<m5train|m5train_b2>/<cost>_future2/scores.csv   the 200 new windows
and reports the PRIMARY comparisons (each M5-trained RL policy minus that option's
primary heuristic) on three window sets:
    future2      the 200 new windows alone (independent replication)
    combined     all 250 windows (secondary)
    by category  FOODS / HOUSEHOLD / HOBBIES within the 250 (exploratory)
B2 rows apply the near-empty rule (drop windows whose oracle profit is below 10% of
the median oracle profit of that window set), as fixed in the B2 design review.  B
rows are shown both on all windows (as pre-registered for B) and with the rule.

Writes results/m5_test_extension.csv and prints a summary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift import stats

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {
    "B": ("m5train", "m5_heuristics.yaml", ["ppo_m5", "sac_m5", "residual5_m5", "ppo_hist5_m5"]),
    "B2": ("m5train_b2", "m5_heuristics_b2.yaml", ["ppo_m5", "sac_m5", "hybrid_m5", "ppo_hist5_m5"]),
}
OFFSET = 1000  # eval_seed offset for the new windows, so the two sets never share a column


def load(results: Path, cost: str) -> pd.DataFrame:
    a = pd.read_csv(results / cost / "scores.csv")
    b = pd.read_csv(results / f"{cost}_future2" / "scores.csv")
    a["set"], b["set"] = "m5future", "m5future2"
    b["eval_seed"] = b["eval_seed"] + OFFSET
    meta = pd.concat([pd.read_csv(ROOT / "data" / "m5_future.csv").assign(eval_seed=lambda d: d.window),
                      pd.read_csv(ROOT / "data" / "m5_future2.csv").assign(eval_seed=lambda d: d.window + OFFSET)])
    df = pd.concat([a, b], ignore_index=True).merge(meta[["eval_seed", "cat_id"]], on="eval_seed")
    df["regime"] = "test"
    return df


def keep_not_empty(df: pd.DataFrame) -> pd.DataFrame:
    oracle = df.groupby("eval_seed").oracle_profit.first()
    return df[df.eval_seed.isin(oracle.index[oracle >= 0.1 * oracle.median()])]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=str(ROOT / "results"),
                    help="folder holding m5train/ and m5train_b2/ (e.g. results/ckpt for best-checkpoint models)")
    args = ap.parse_args()
    rroot = Path(args.results_root)
    rows = []
    for opt, (folder, hfile, rl) in OPTIONS.items():
        for cost in ("backlog", "lostsales"):
            primary = yaml.safe_load((ROOT / "configs" / hfile).read_text())[cost]["primary"]
            heur = "sS_m5" if primary == "sS" else "capped_m5"
            df = load(rroot / folder, cost)
            for rule in ([True] if opt == "B2" else [False, True]):
                for label, sub in (("future2", df[df.set == "m5future2"]), ("combined", df)):
                    sub = keep_not_empty(sub) if rule else sub
                    views = [(label, sub)]
                    if label == "combined":
                        views += [(f"category {c}", sub[sub.cat_id == c]) for c in ("FOODS", "HOUSEHOLD", "HOBBIES")]
                    for name, v in views:
                        n = v.eval_seed.nunique()
                        if n < 5:
                            continue
                        H = stats.score_matrix(v, heur, "test")
                        for pol in rl:
                            if pol not in set(v.policy):
                                continue
                            A = stats.score_matrix(v, pol, "test")
                            d, p = stats.paired_difference(A, H)
                            dc, _ = stats.paired_difference(A, H, level=1 - 0.05 / len(rl))
                            verdict = ("beats" if dc.lo > 0 else "beats (95% only)" if d.lo > 0 else
                                       "loses" if d.hi < 0 else "tie")
                            pr = v[v.policy == pol]
                            ph = v[v.policy == heur]
                            rows.append({"option": opt, "cost": cost, "near_empty_rule": rule, "windows": name,
                                         "n_windows": n, "policy": pol, "heuristic": heur, "diff": d.value,
                                         "lo": d.lo, "hi": d.hi, "lo_bonf": dc.lo, "hi_bonf": dc.hi,
                                         "prob_improvement": p.value, "verdict": verdict,
                                         "profit_ratio_policy": 100 * pr.profit.sum() / pr.oracle_profit.sum(),
                                         "profit_ratio_heuristic": 100 * ph.profit.sum() / ph.oracle_profit.sum()})
    out = pd.DataFrame(rows)
    out.to_csv(rroot / "m5_test_extension.csv", index=False)
    pd.set_option("display.width", 200)
    show = out.copy()
    show["interval"] = show.apply(lambda r: f"[{r.lo:+.1f}, {r.hi:+.1f}]", axis=1)
    show["ratio (pol / heur)"] = show.apply(lambda r: f"{r.profit_ratio_policy:.1f} / {r.profit_ratio_heuristic:.1f}", axis=1)
    print(show[["option", "cost", "near_empty_rule", "windows", "n_windows", "policy", "heuristic", "diff", "interval",
                "verdict", "ratio (pol / heur)"]].round(2).to_string(index=False))
    print(f"\nwrote {rroot / 'm5_test_extension.csv'}")


if __name__ == "__main__":
    main()
