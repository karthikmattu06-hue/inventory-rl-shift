"""Build the time-split M5 files for option B: train on earlier real history, test on later demand.

Usage (repo root)::

    python scripts/build_m5_pool.py data/m5/sales_train_evaluation.csv

Protocol fixed 2026-11-11 (claude/design-review-m5-training-2026-11-11.md), before
any option-B run.  The candidate rule is the one in scripts/build_m5_windows.py:
a candidate is (series, first test day s) with 28 days of history before s and
60 days from s; it is usable if the HISTORY averages at least 8 units a day and
at least 80% of history days have sales.  Each window is scaled by
20 / history mean.  Day indices below are 0-based (d_1 is index 0).

The split, in time:

    training period   every day of history AND window is before index 1500
    gap               indices 1500 .. 1599 are never used
    test period       the history starts at index 1600 or later

Three files, all in the same format as data/m5_windows.csv (d00 .. d59 = the
60 scaled demand values):

    data/m5_val.csv     10 windows from the training period (seed 2031, one
                        per series).  Used only for the learning curve.
    data/m5_pool.csv    5,000 windows from the training period (seed 2030, at
                        most 2 per series, never a validation series).  Each
                        training episode replays one at random.
    data/m5_future.csv  50 windows from the test period (seed 2027, one per
                        series).  The option-B test set, "M5-future".

Option B2 (claude/design-review-b2-tuning-2026-11-12.md) adds a time-based
validation period for choosing settings:

    data/m5_pool2.csv   5,000 windows that end before index 1300 (seed 2040, at
                        most 2 per series).  B2 training pool.
    data/m5_val2.csv    100 windows whose history starts at index 1300 or later
                        and that end before index 1500 (seed 2041, one per
                        series).  B2 validation set.

Each set has its own seed, so adding B2 leaves the first three files unchanged.

Test-set extension (claude/design-review-test-extension-2026-11-16.md):

    data/m5_future2.csv 200 more test-period windows (seed 2028, one per series,
                        no series from m5_future.csv).  A disclosed robustness
                        check added after the 50-window results were seen.

Why at most 2 per series in the pool: 5,000 windows from 2,700 series needs
some repeats, and a cap keeps a few long-lived series from filling the pool
with near-copies of themselves.  Why validation series are kept out of the pool:
a validation window that overlaps a training window from the same series would
make the learning curve look better than it is.

The same item-store CAN appear in the pool and in M5-future.  That is the
point of a time split: a retailer trains on an item's past and uses the policy
on its future.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORY, WINDOW = 28, 60
MIN_HISTORY_MEAN, MIN_NONZERO, TARGET_MEAN = 8.0, 0.80, 20.0
TRAIN_END = 1500     # training windows: last day index < 1500
TEST_START = 1600    # test windows: first history day index >= 1600
SETS = {  # name: (period, how many, seed, max windows per series)
    "val": ("train", 10, 2031, 1),
    "pool": ("train", 5000, 2030, 2),
    "future": ("test", 50, 2027, 1),
    # Option B2 (design review 2026-11-12): a time-based validation period for tuning.
    "pool2": ("train2", 5000, 2040, 2),
    "val2": ("val2", 100, 2041, 1),
    # Test-set extension (design review 2026-11-16): 200 more test-period windows, none from a
    # series already in m5_future.csv, so no new window can overlap the first 50.
    "future2": ("test", 200, 2028, 1),
}
EXCLUDE = {"pool": "val", "future2": "future"}  # set -> set whose series it must not reuse
TRAIN2_END = 1300    # B2 training windows: last day index < 1300
# B2 validation windows: history starts at index >= 1300 and the window ends before index 1500


def rolling(a: np.ndarray, n: int) -> np.ndarray:
    """Sum of every length-n run along axis 1 (column j = sum of a[:, j : j + n])."""
    c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
    return c[:, n:] - c[:, :-n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="path to M5 sales_train_evaluation.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    day_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[day_cols].to_numpy(dtype=np.float64)
    n_days = sales.shape[1]

    n_starts = n_days - HISTORY - WINDOW + 1                       # column j <-> first test day s = j + 28
    hist_mean = rolling(sales, HISTORY)[:, :n_starts] / HISTORY
    hist_nonzero = rolling((sales > 0).astype(float), HISTORY)[:, :n_starts] / HISTORY
    usable = (hist_mean >= MIN_HISTORY_MEAN) & (hist_nonzero >= MIN_NONZERO)
    s = np.arange(n_starts) + HISTORY                              # first test day (0-based)
    period_mask = {"train": (s + WINDOW - 1 < TRAIN_END), "test": (s - HISTORY >= TEST_START),
                   "train2": (s + WINDOW - 1 < TRAIN2_END),
                   "val2": (s - HISTORY >= TRAIN2_END) & (s + WINDOW - 1 < TRAIN_END)}

    chosen: dict[str, set[int]] = {}                               # series used by each set
    for name, (period, n_keep, seed, per_series) in SETS.items():
        series_idx, start_col = np.nonzero(usable & period_mask[period][None, :])
        print(f"{name}: {len(series_idx):,} candidates from {len(np.unique(series_idx))} series")
        order = np.random.default_rng(seed).permutation(len(series_idx))
        rows, count = [], {}
        for k in order:
            i, j = int(series_idx[k]), int(start_col[k])
            if (name in EXCLUDE and i in chosen[EXCLUDE[name]]) or count.get(i, 0) >= per_series:
                continue
            count[i] = count.get(i, 0) + 1
            first = j + HISTORY
            scaled = sales[i, first : first + WINDOW] * (TARGET_MEAN / hist_mean[i, j])
            rows.append({
                "window": len(rows), "id": df.at[i, "id"], "cat_id": df.at[i, "cat_id"], "store_id": df.at[i, "store_id"],
                "start_day": day_cols[first], "end_day": day_cols[first + WINDOW - 1],
                "history_mean": round(hist_mean[i, j], 4), "scale": round(TARGET_MEAN / hist_mean[i, j], 6),
                "window_mean_scaled": round(scaled.mean(), 3),
                "last20_vs_first20": round(scaled[-20:].mean() / max(scaled[:20].mean(), 1e-9), 3),
                "max_scaled": round(scaled.max(), 2),
                **{f"d{t:02d}": round(v, 4) for t, v in enumerate(scaled)},
            })
            if len(rows) == n_keep:
                break
        chosen[name] = set(count)
        out = pd.DataFrame(rows)
        path = Path(args.out_dir) / f"m5_{name}.csv"
        out.to_csv(path, index=False)
        days = out.start_day.str[2:].astype(int)
        print(f"  kept {len(out)} -> {path}  (md5 {hashlib.md5(path.read_bytes()).hexdigest()})")
        print(f"  first test day d_{days.min()} .. d_{days.max()}; last day d_{out.end_day.str[2:].astype(int).max()}; "
              f"{out.id.nunique()} series; rise >20%: {(out.last20_vs_first20 > 1.2).sum()}, "
              f"fall >20%: {(out.last20_vs_first20 < 1 / 1.2).sum()}")


if __name__ == "__main__":
    main()
