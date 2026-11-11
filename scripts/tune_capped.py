"""Tune the capped base-stock heuristic's two parameters on stationary demand (lost sales).

Usage (repo root, venv active)::

    python scripts/tune_capped.py

Same rule as for the RL settings: tune on STATIONARY demand only, on the tuning
seeds (configs/rl.yaml :: tuning_seeds, 100-109), never on the reporting seeds
or the shifted regimes.  Lost sales, 60-period episodes.

Grid: level (scales the order-up-to targets) x cap (largest single order as a
multiple of mean demand; inf = no cap, i.e. plain echelon base-stock).  The
pair with the highest mean % of oracle wins; ties go to the smaller level and
then the smaller cap.

Writes configs/capped_basestock.yaml (the chosen pair, read by run_grid.py)
and results/lostsales/capped_tuning.csv (the whole grid).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift.evaluate import evaluate
from invshift.policies.capped import CappedBaseStockPolicy

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
CAPS = [1.0, 1.25, 1.5, 2.0, 3.0, float("inf")]
PERIODS = 60


def main() -> None:
    seeds = yaml.safe_load((ROOT / "configs" / "rl.yaml").read_text())["tuning_seeds"]
    pols = {(lv, cp): (lambda e, s, lv=lv, cp=cp: CappedBaseStockPolicy(e, level=lv, cap=cp)) for lv in LEVELS for cp in CAPS}
    df = evaluate({f"{lv}|{cp}": f for (lv, cp), f in pols.items()}, regimes=["stationary"], seeds=seeds,
                  backlog=False, num_periods=PERIODS, verbose=False)
    g = df.groupby("policy").agg(pct_of_oracle=("pct_of_oracle", "mean"), fill_rate=("fill_rate", "mean")).reset_index()
    g[["level", "cap"]] = g["policy"].str.split("|", expand=True).astype(float)
    g = g.sort_values(["pct_of_oracle", "level", "cap"], ascending=[False, True, True]).reset_index(drop=True)
    out = ROOT / "results" / "lostsales"
    out.mkdir(parents=True, exist_ok=True)
    g.drop(columns="policy").to_csv(out / "capped_tuning.csv", index=False)
    best = g.iloc[0]
    cap = None if np.isinf(best.cap) else float(best.cap)  # YAML-friendly: null = no cap
    (ROOT / "configs" / "capped_basestock.yaml").write_text(
        "# Capped base-stock parameters, chosen by scripts/tune_capped.py on stationary demand,\n"
        "# lost sales, 60-period episodes, tuning seeds 100-109.  Do not edit by hand.\n"
        f"level: {float(best.level)}\ncap: {cap}   # null = no cap\n"
        f"tuning_pct_of_oracle: {round(float(best.pct_of_oracle), 2)}\n")
    pivot = g.pivot(index="level", columns="cap", values="pct_of_oracle").round(1)
    print("mean % of oracle on the tuning seeds (rows: level, columns: cap)\n")
    print(pivot.to_string())
    print(f"\nchosen: level {best.level}, cap {'none' if cap is None else cap} -> {best.pct_of_oracle:.1f}% "
          f"(fill rate {best.fill_rate:.2f}); wrote configs/capped_basestock.yaml")


if __name__ == "__main__":
    main()
