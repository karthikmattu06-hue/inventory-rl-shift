"""Rung-2 failure diagnosis (claude/design-review-debugging-ladder-2026-11-16.md, "what happens if a
check fails"): PPO's deterministic newsvendor order lands near 32 units instead of q* = 24.

Hypothesis: PPO optimises the expected reward of its STOCHASTIC policy (mean + Gaussian noise, with
the env clipping to [0, 100]).  With an asymmetric cost (a unit short costs 4x a unit over), noise
in the order makes ordering more pay off, so the best MEAN of a noisy policy sits above q*.  If so,
PPO's mean is right for the objective it optimises, the gap shrinks as its noise shrinks, and SAC
(whose critic scores the actual action) is unaffected.  That is a property of the algorithm, not a
bug in our pipeline.

Tests:
  1. For PPO seed 0 at 100k steps: read the learned std, compute the mean that minimises the
     expected cost of the noisy policy (with clipping), and compare with the learned mean.
  2. Train PPO seed 0 for 500k steps: does the std shrink and the mean move toward 24?
  3. Read the learned std of a real inventory PPO model (runs/ppo/final: 1M steps, steady demand),
     and compare its deterministic and noisy scores on stationary demand.

Usage (repo root):  python scripts/ladder_diag.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ladder", ROOT / "scripts" / "ladder.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
OUT = ROOT / "results" / "ladder"


def noisy_cost(mu_units: float, sigma_units: float, n: int = 200_000, seed: int = 0) -> float:
    """Expected cost of ordering clip(mu + sigma*N(0,1), 0, 100) against Poisson(20) demand (Monte Carlo)."""
    rng = np.random.default_rng(seed)
    q = np.clip(mu_units + sigma_units * rng.standard_normal(n), 0, 100)
    d = rng.poisson(L.MEAN_D, n)
    return float(np.mean(L.OVER * np.maximum(q - d, 0) + L.UNDER * np.maximum(d - q, 0)))


def analyse(model, vn, steps: int) -> dict:
    obs = vn.normalize_obs(np.ones((1, 1), dtype=np.float32))
    a_mean = float(model.predict(obs, deterministic=True)[0][0][0])
    std_a = float(np.exp(model.policy.log_std.detach().numpy())[0])   # in [-1, 1] action units
    mu, sigma = (a_mean + 1) / 2 * 100, std_a / 2 * 100                 # in order units
    grid = np.arange(15, 45, 0.5)
    best_mu = float(grid[np.argmin([noisy_cost(m, sigma) for m in grid])])
    return {"steps": steps, "learned_mean_units": round(mu, 2), "learned_std_units": round(sigma, 2),
            "best_mean_for_that_noise": best_mu, "q_star_deterministic": L.Q_STAR,
            "noisy_cost_at_learned_mean": round(noisy_cost(mu, sigma), 3),
            "noisy_cost_at_q_star": round(noisy_cost(L.Q_STAR, sigma), 3)}


def main() -> None:
    import sys
    rows = []
    prev = OUT / "newsvendor_diagnosis.json"
    if "--std-only" in sys.argv and prev.exists():
        rows = json.loads(prev.read_text())["newsvendor"]
    for steps in ([] if "--std-only" in sys.argv else (100_000, 500_000)):
        model, vn = L.train("ppo", L.newsvendor_env, steps, 0, 10**9, [], {})
        r = analyse(model, vn, steps)
        rows.append(r)
        print(r, flush=True)

    stds = {}
    for name in ("final",):
        for run in sorted((ROOT / "runs" / "ppo" / name).glob("seed*/model.zip")):
            m = PPO.load(run, device="cpu")
            s = np.exp(m.policy.log_std.detach().numpy()) / 2 * 100  # per link, in order units
            stds[f"{name}/{run.parent.name}"] = [round(float(v), 2) for v in s]
    print("inventory PPO std per link (units):", stds, flush=True)
    (OUT / "newsvendor_diagnosis.json").write_text(json.dumps({"newsvendor": rows, "inventory_ppo_std_units": stds}, indent=1))


if __name__ == "__main__":
    main()
