"""Confidence intervals and comparisons for Stage 2, following Agarwal et al. (2021).

The problem in one paragraph
----------------------------
A score here is "% of oracle" on one demand path.  An RL policy's score
depends on two kinds of luck: which training run we got (5 training seeds)
and which demand path it faced (10 evaluation seeds).  A classical rule has
only the second kind.  A confidence interval has to reflect both, or it will
look more certain than it is.

The bootstrap, by analogy
-------------------------
Imagine the 10 demand paths are 10 marbles in a bag.  We do not know what the
"true" average over all possible paths is, so we pretend the bag *is* the
world: draw 10 marbles with replacement (some twice, some not at all),
compute the average, put them back, repeat 10,000 times.  The spread of those
10,000 averages is how much the answer could move if we had seen different
paths.  For RL we do this twice per round: first draw 5 training runs with
replacement, then draw 10 paths with replacement.  The middle 95% of the
results is the 95% confidence interval ("percentile bootstrap").

Pairing
-------
Every policy faced the *same* 10 paths in a regime.  When we compare two
policies we draw one set of path indices per round and use it for both, so an
unusually easy path helps both sides equally and cancels in the difference.
Training runs are drawn independently per RL policy (PPO run 3 has nothing to
do with SAC run 3).

Across regimes (the robustness "drop"), paths with the same seed number are
different demand paths, so paths are drawn independently per regime.  The
*training runs* are the same models in both regimes, so those are drawn once
and shared: run 2's stationary score is compared with run 2's shifted score.

Data layout used throughout
---------------------------
``scores``: array of shape (n_runs, n_paths).  A classical rule is just
n_runs = 1 (one "run", no training luck), so the same code serves both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

DEFAULT_REPS = 10_000


@dataclass
class Estimate:
    """A point estimate with a 95% confidence interval."""

    value: float
    lo: float
    hi: float

    def fmt(self, digits: int = 1) -> str:
        return f"{self.value:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


# --------------------------------------------------------------------------
# Statistics computed on one (runs x paths) matrix
# --------------------------------------------------------------------------
def mean_score(m: np.ndarray) -> float:
    """Mean over every (run, path) cell = average profit a user of this method should expect."""
    return float(np.mean(m))


def iqm(m: np.ndarray) -> float:
    """Interquartile mean: drop the top and bottom 25% of cells, average the rest.
    Agarwal et al. recommend it because it is less swayed by one lucky or unlucky run."""
    return float(trim_mean(m, 0.25, axis=None))


def prob_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y): chance that a random run of X beats a random run of Y on the same path.

    For each path, compare every run of X with every run of Y (ties count half),
    then average over paths.  This is exactly rliable's ``probability_of_improvement``
    with demand paths playing the role of its "tasks" (checked in tests).
    """
    gt = (x[:, None, :] > y[None, :, :]).mean(axis=(0, 1))  # per path
    eq = (x[:, None, :] == y[None, :, :]).mean(axis=(0, 1))
    return float(np.mean(gt + 0.5 * eq))


# --------------------------------------------------------------------------
# Resampling helpers
# --------------------------------------------------------------------------
def _draw(rng: np.random.Generator, n: int, reps: int) -> np.ndarray:
    """reps rows of n indices drawn with replacement."""
    return rng.integers(0, n, size=(reps, n))


def _resample(m: np.ndarray, runs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """m[runs][:, paths] for one bootstrap round."""
    return m[np.ix_(runs, paths)]


def _ci(point: float, samples: np.ndarray, level: float = 0.95) -> Estimate:
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return Estimate(point, float(lo), float(hi))


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------
def interval(m: np.ndarray, stat=mean_score, reps: int = DEFAULT_REPS, seed: int = 0) -> Estimate:
    """CI for one policy in one regime: resample runs, then paths."""
    rng = np.random.default_rng(seed)
    R, P = _draw(rng, m.shape[0], reps), _draw(rng, m.shape[1], reps)
    samples = np.array([stat(_resample(m, R[b], P[b])) for b in range(reps)])
    return _ci(stat(m), samples)


def paired_difference(a: np.ndarray, b: np.ndarray, reps: int = DEFAULT_REPS, seed: int = 0,
                      level: float = 0.95) -> tuple[Estimate, Estimate]:
    """mean(A) - mean(B) and P(A > B) in the same regime, with shared path draws.

    Returns (difference in points of % of oracle, probability of improvement).
    ``level`` is the interval's coverage (0.95 by default; e.g. 1 - 0.05/4 for a
    Bonferroni correction over four comparisons).
    """
    assert a.shape[1] == b.shape[1], "both policies must be scored on the same paths"
    rng = np.random.default_rng(seed)
    P = _draw(rng, a.shape[1], reps)
    Ra, Rb = _draw(rng, a.shape[0], reps), _draw(rng, b.shape[0], reps)
    diff = np.empty(reps)
    poi = np.empty(reps)
    for k in range(reps):
        ak, bk = _resample(a, Ra[k], P[k]), _resample(b, Rb[k], P[k])
        diff[k] = ak.mean() - bk.mean()
        poi[k] = prob_improvement(ak, bk)
    return _ci(a.mean() - b.mean(), diff, level), _ci(prob_improvement(a, b), poi, level)


def drop(shifted: np.ndarray, base: np.ndarray, reps: int = DEFAULT_REPS, seed: int = 0) -> Estimate:
    """Robustness: mean(shifted regime) - mean(stationary) for the same policy.

    Rows are the same training runs in both matrices, so runs are drawn once and
    shared; paths are different demand paths, so they are drawn separately.
    Negative = the policy lost that many points of % of oracle under the shift.
    """
    assert shifted.shape[0] == base.shape[0], "same training runs in both regimes"
    rng = np.random.default_rng(seed)
    R = _draw(rng, base.shape[0], reps)
    Ps, Pb = _draw(rng, shifted.shape[1], reps), _draw(rng, base.shape[1], reps)
    samples = np.array([_resample(shifted, R[k], Ps[k]).mean() - _resample(base, R[k], Pb[k]).mean() for k in range(reps)])
    return _ci(shifted.mean() - base.mean(), samples)


def score_matrix(df: pd.DataFrame, policy: str, regime: str, value: str = "pct_of_oracle") -> np.ndarray:
    """(runs x paths) matrix from results/stage2_scores.csv rows.

    Classical policies (no train_seed) become a single row.  Paths are sorted by
    eval_seed so column k is the same demand path for every policy.
    """
    sub = df[(df["policy"] == policy) & (df["regime"] == regime)].copy()
    if sub.empty:
        raise KeyError(f"no rows for policy={policy!r}, regime={regime!r}")
    sub["train_seed"] = sub["train_seed"].fillna(-1)
    wide = sub.pivot(index="train_seed", columns="eval_seed", values=value).sort_index(axis=0).sort_index(axis=1)
    if wide.isna().any().any():
        raise ValueError(f"{policy}/{regime}: some (run, path) cells are missing")
    return wide.to_numpy()
