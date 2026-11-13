"""Option B: re-tune the heuristics on the same M5 history the RL policies train on.

Usage (repo root, venv active, after scripts/build_m5_pool.py)::

    python scripts/tune_heuristics_m5.py            # both cost structures
    python scripts/tune_heuristics_m5.py --windows 20   # quick check

Fairness rule (design review 2026-11-11): the RL policies in option B learn from
the training pool (data/m5_pool.csv).  A heuristic tuned on synthetic stationary
demand would be at a disadvantage, so each heuristic is re-tuned here on the
first ``--windows`` pool windows (200 by default; the pool is already in random
order).  The test windows (data/m5_future.csv) are never touched.

Two heuristic families, each tuned under backlog and under lost sales:

    (s,S) + k   service level (sets the reorder point) x offset k (extra units
                per link per period).  service 0.95, k 0 is the plain blind (s,S).
    capped BS   level x cap, the same grid as scripts/tune_capped.py.

The best mean % of oracle wins; ties go to the smaller parameters.  The PRIMARY
heuristic for the option-B test (fixed before any test window was scored) is,
for each cost structure, whichever of the two tuned families scores higher on
these training windows: the strongest heuristic the same history supports.

Writes configs/m5_heuristics.yaml (read by scripts/run_m5future.py) and
results/m5train/heuristic_tuning.csv (the whole grid).

Option B2 (``--b2``, claude/design-review-b2-tuning-2026-11-12.md): the same grids
are scored on the 100 B2 validation windows (data/m5_val2.csv) and chosen by the
B2 rule that also selects the RL settings: the highest VALIDATION PROFIT RATIO
(total profit / total oracle profit); a tie within 0.05 points goes to the
configuration listed first in the grid.  Writes configs/m5_heuristics_b2.yaml
and results/m5train_b2/heuristic_tuning.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift.evaluate import evaluate
from invshift.policies.capped import CappedBaseStockPolicy
from invshift.policies.control import OffsetSSPolicy

ROOT = Path(__file__).resolve().parents[1]
SERVICE = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
OFFSETS = [0, 1, 2, 3, 5, 10]
LEVELS = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.5, 3.0]  # wider than tune_capped.py: 2.0 was hit
CAPS = [1.0, 1.25, 1.5, 2.0, 3.0, float("inf")]


def grid() -> dict:
    """name -> (family, params, factory)."""
    out = {}
    for sl in SERVICE:
        for k in OFFSETS:
            out[f"sS|{sl}|{k}"] = ("sS", {"service_level": sl, "offset": k},
                                   lambda e, s, sl=sl, k=k: OffsetSSPolicy(e, k, service_level=sl))
    for lv in LEVELS:
        for cp in CAPS:
            out[f"capped|{lv}|{cp}"] = ("capped", {"level": lv, "cap": cp},
                                        lambda e, s, lv=lv, cp=cp: CappedBaseStockPolicy(e, level=lv, cap=cp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", type=int, default=None, help="how many windows to tune on (default: B 200, B2 all 100)")
    ap.add_argument("--b2", action="store_true", help="option B2: choose on the validation windows by profit ratio")
    args = ap.parse_args()
    wset = "m5val2" if args.b2 else "m5pool"
    n = args.windows or (100 if args.b2 else 200)
    metric = "profit_ratio" if args.b2 else "pct_of_oracle"
    g = grid()
    factories = {name: f for name, (_, _, f) in g.items()}
    chosen, tables = {}, []
    for backlog in (True, False):
        cost = "backlog" if backlog else "lostsales"
        parts = []
        for k in range(n):  # one window = one demand path; replayed exactly, so seed is irrelevant
            parts.append(evaluate(factories, regimes=[f"{wset}:{k}"], seeds=[0], backlog=backlog, verbose=False))
            if (k + 1) % 50 == 0:
                print(f"[{cost}] {k + 1}/{n} windows")
        df = pd.concat(parts)
        t = df.groupby("policy").agg(pct_of_oracle=("pct_of_oracle", "mean"), fill_rate=("fill_rate", "mean"),
                                     profit=("profit", "sum"), oracle=("oracle_profit", "sum")).reset_index()
        t["profit_ratio"] = 100 * t.profit / t.oracle
        order = {name: i for i, name in enumerate(g)}  # grid order, for the B2 tie rule
        t["family"] = t.policy.map(lambda n: g[n][0])
        t["a"] = t.policy.map(lambda n: list(g[n][1].values())[0])
        t["b"] = t.policy.map(lambda n: list(g[n][1].values())[1])
        t["cost"] = cost
        tables.append(t)
        chosen[cost] = {}
        for fam, sub in t.groupby("family"):
            if args.b2:  # best profit ratio; within 0.05 of it, the first configuration in grid order
                near = sub[sub.profit_ratio >= sub.profit_ratio.max() - 0.05]
                best = near.loc[near.policy.map(order).idxmin()]
            else:
                best = sub.sort_values(["pct_of_oracle", "a", "b"], ascending=[False, True, True]).iloc[0]
            params = dict(g[best.policy][1])
            params = {k: (None if isinstance(v, float) and np.isinf(v) else float(v)) for k, v in params.items()}
            chosen[cost][fam] = {**params, f"tuning_{metric}": round(float(best[metric]), 2)}
            plain = "sS|0.95|0" if fam == "sS" else "capped|1.0|inf"
            print(f"[{cost}] {fam}: best {params} -> {best[metric]:.2f} ({metric})  "
                  f"(untuned {plain.split('|', 1)[1]}: {t.set_index('policy').at[plain, metric]:.2f})")
        chosen[cost]["primary"] = max(("sS", "capped"), key=lambda f: chosen[cost][f][f"tuning_{metric}"])
        print(f"[{cost}] primary heuristic: {chosen[cost]['primary']}")
    out = ROOT / "results" / ("m5train_b2" if args.b2 else "m5train")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).drop(columns="policy").rename(columns={"a": "param1", "b": "param2"}).to_csv(
        out / "heuristic_tuning.csv", index=False)
    what = (f"the {n} B2 validation windows by profit ratio (option B2)" if args.b2
            else f"the first {n} pool windows (option B)")
    header = (f"# Heuristic parameters chosen by scripts/tune_heuristics_m5.py on\n# {what}.  Do not edit by hand.\n"
              "# sS: service_level and offset of (s,S)+k.  capped: level and cap (null = no cap).\n")
    cfg = ROOT / "configs" / ("m5_heuristics_b2.yaml" if args.b2 else "m5_heuristics.yaml")
    cfg.write_text(header + yaml.safe_dump(chosen, sort_keys=True))
    print(f"wrote {cfg.relative_to(ROOT)} and {(out / 'heuristic_tuning.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
