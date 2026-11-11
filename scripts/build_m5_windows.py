"""Build the M5 real-demand test windows (protocol fixed 2026-11-11, before any result was seen).

Usage (repo root)::

    python scripts/build_m5_windows.py data/m5/sales_train_evaluation.csv

Source: M5 (Walmart daily unit sales), Makridakis, Spiliotis & Assimakopoulos,
"M5 accuracy competition: Results, findings, and conclusions", International
Journal of Forecasting 38(4):1346-1364, 2022.  The file has one row per
item-store series (30,490) and one column per day (d_1 ... d_1941).

The rule, step by step (one period of the simulator = one day):

1.  A candidate is (series, start day s) such that there are 28 days of
    history (days s-28 .. s-1) and a 60-day test window (days s .. s+59).
2.  A candidate is usable only if its HISTORY averages at least 8 units per
    day and at least 80% of the history days have sales.  The test window
    itself is never looked at when deciding, so no window is chosen for what
    it contains.  (8 and 80% are the thresholds the gym-invmgmt adapter uses.)
3.  Shuffle all usable candidates with a fixed random seed (2026) and walk
    down the shuffled list, keeping a candidate only if its series has not
    been used yet, until 50 are kept.  So: 50 windows, at most one per series,
    each equally likely among usable candidates.
4.  Scale each window by 20 / (history mean).  Demand then starts at the
    level every policy was built for (mean 20), and any rise or fall relative
    to the recent past remains a real shift for the policy.

Why not the package's own m5_wide_csv_to_spec: it picks ONE window from ONE
series, the one with the highest coefficient of variation, i.e. a single
hand-picked trace.

Writes data/m5_windows.csv: one row per window (index 0..49) with the series
id, its category and store, the start and end day, the history mean, the
scale factor, summary numbers, and the 60 scaled demand values d00 .. d59.
This small file is committed; the 122 MB source file is not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORY, WINDOW = 28, 60
MIN_HISTORY_MEAN, MIN_NONZERO = 8.0, 0.80
N_WINDOWS, SEED, TARGET_MEAN = 50, 2026, 20.0
CAPACITY = 100.0  # factory production limit per period, for the report line only


def rolling(a: np.ndarray, n: int) -> np.ndarray:
    """Sum of every length-n run along axis 1 (column j = sum of a[:, j : j + n])."""
    c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
    return c[:, n:] - c[:, :-n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="path to M5 sales_train_evaluation.csv")
    ap.add_argument("--out", default=str(ROOT / "data" / "m5_windows.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    day_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[day_cols].to_numpy(dtype=np.float64)  # series x days
    n_series, n_days = sales.shape

    # History statistics for every possible start day s (history = s-28 .. s-1).
    hist_sum = rolling(sales, HISTORY)                 # column j = days j .. j+27
    hist_nz = rolling((sales > 0).astype(float), HISTORY)
    n_starts = n_days - HISTORY - WINDOW + 1           # s runs from 28 to n_days-60
    hist_mean = hist_sum[:, :n_starts] / HISTORY       # column j <-> start day s = j + 28
    hist_nonzero = hist_nz[:, :n_starts] / HISTORY
    usable = (hist_mean >= MIN_HISTORY_MEAN) & (hist_nonzero >= MIN_NONZERO)

    series_idx, start_col = np.nonzero(usable)
    print(f"{n_series} series x {n_days} days; usable (series, start) candidates: {len(series_idx):,} "
          f"from {len(np.unique(series_idx))} series")

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(series_idx))
    rows, used = [], set()
    for k in order:
        i, j = int(series_idx[k]), int(start_col[k])
        if i in used:
            continue
        used.add(i)
        s = j + HISTORY                                  # 0-based index of the first test day
        window = sales[i, s : s + WINDOW]
        scale = TARGET_MEAN / hist_mean[i, j]
        scaled = window * scale
        rows.append({
            "window": len(rows), "id": df.at[i, "id"], "cat_id": df.at[i, "cat_id"], "store_id": df.at[i, "store_id"],
            "start_day": day_cols[s], "end_day": day_cols[s + WINDOW - 1],
            "history_mean": round(hist_mean[i, j], 4), "scale": round(scale, 6),
            "window_mean_scaled": round(scaled.mean(), 3),
            "last20_vs_first20": round(scaled[-20:].mean() / max(scaled[:20].mean(), 1e-9), 3),
            "max_scaled": round(scaled.max(), 2),
            **{f"d{t:02d}": round(v, 4) for t, v in enumerate(scaled)},
        })
        if len(rows) == N_WINDOWS:
            break

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"kept {len(out)} windows -> {args.out}")
    print(f"categories: {out.cat_id.value_counts().to_dict()}; stores: {out.store_id.nunique()}")
    print(f"scaled window mean: median {out.window_mean_scaled.median():.1f}, "
          f"range {out.window_mean_scaled.min():.1f} to {out.window_mean_scaled.max():.1f}")
    print(f"last 20 days vs first 20 days: {(out.last20_vs_first20 > 1.2).sum()} rise >20%, "
          f"{(out.last20_vs_first20 < 1 / 1.2).sum()} fall >20%")
    print(f"windows with any day above the factory capacity ({CAPACITY:.0f}): {(out.max_scaled > CAPACITY).sum()}")


if __name__ == "__main__":
    main()
