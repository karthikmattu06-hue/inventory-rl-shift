"""Debugging-ladder checks from Baheri's guide (slide 38), fixed in
claude/design-review-debugging-ladder-2026-11-16.md before running.

    rung 3  our PPO settings solve CartPole-v1; our SAC settings solve Pendulum-v1
    rung 2  our PPO and SAC, through our own ScaleAction wrapper, find the known
            optimum of a one-period newsvendor

Usage (repo root)::

    python scripts/ladder.py cartpole      # PPO, 200k steps, seeds 0-4
    python scripts/ladder.py pendulum      # SAC, 30k steps, seeds 0-4
    python scripts/ladder.py newsvendor    # PPO 100k and SAC 30k, seeds 0-4 (pre-registered)
    python scripts/ladder.py newsvendor_ppo500k   # follow-up after the PPO 100k failure
    python scripts/ladder.py summary       # pass/fail table from the saved CSVs

Everything uses the hyper-parameters in configs/rl.yaml unchanged and the same
VecNormalize setup as scripts/train.py (running observation statistics, reward
scaling with the training discount).  Results go to results/ladder/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from invshift.wrappers import ScaleAction  # noqa: E402  (our own action scaling, under test in rung 2)

OUT = ROOT / "results" / "ladder"
CFG = yaml.safe_load((ROOT / "configs" / "rl.yaml").read_text())
SEEDS = [0, 1, 2, 3, 4]
EVAL_SEEDS = list(range(1000, 1020))  # 20 fresh episodes, never used in training

# ---- rung 2: one-period newsvendor --------------------------------------------------------
OVER, UNDER, MEAN_D = 0.25, 1.0, 20  # cost per unsold unit, per unit short; Poisson demand mean
CR = UNDER / (UNDER + OVER)          # critical ratio 0.8
Q_STAR = int(poisson.ppf(CR, MEAN_D))  # smallest q with P(D <= q) >= 0.8


def expected_cost(q: float) -> float:
    """Exact expected newsvendor cost of ordering q units (sums the Poisson pmf)."""
    d = np.arange(0, 200)
    p = poisson.pmf(d, MEAN_D)
    return float(np.sum(p * (OVER * np.maximum(q - d, 0) + UNDER * np.maximum(d - q, 0))))


class Newsvendor(gym.Env):
    """One order, one random demand, done.  The answer is known exactly (Q_STAR)."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, 100.0, shape=(1,), dtype=np.float64)  # units

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(1, dtype=np.float32), {}

    def step(self, action):
        q = float(action[0])
        d = self.np_random.poisson(MEAN_D)
        cost = OVER * max(q - d, 0) + UNDER * max(d - q, 0)
        # terminated (not truncated): the single-period task really ends, so there is no future value
        return np.ones(1, dtype=np.float32), -cost, True, False, {"cost": cost}


def newsvendor_env():
    return ScaleAction(Newsvendor(), max_order=100)


# ---- shared machinery ----------------------------------------------------------------------
def make_venv(make_env, n_envs: int, seed: int) -> VecNormalize:
    venv = DummyVecEnv([make_env for _ in range(n_envs)])
    venv.seed(seed)
    return VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=CFG["gamma"])  # as in train.py


def evaluate(model, vecnorm: VecNormalize, make_env, seeds) -> list[float]:
    """Deterministic episodes on fresh seeds, observations normalised with frozen statistics."""
    returns = []
    for s in seeds:
        env = make_env()
        obs, _ = env.reset(seed=s)
        total, done = 0.0, False
        while not done:
            a, _ = model.predict(vecnorm.normalize_obs(obs[None].astype(np.float32)), deterministic=True)
            obs, r, term, trunc, _ = env.step(a[0])
            total += r
            done = term or trunc
        returns.append(total)
    return returns


class Curve(BaseCallback):
    def __init__(self, vecnorm, make_env, every: int, rows: list, tag: dict):
        super().__init__()
        self.vecnorm, self.make_env, self.every, self.rows, self.tag = vecnorm, make_env, every, rows, tag
        self.next = 0

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            r = evaluate(self.model, self.vecnorm, self.make_env, EVAL_SEEDS[:5])
            self.rows.append({**self.tag, "timesteps": self.num_timesteps, "mean_return": float(np.mean(r))})
            self.next += self.every
        return True


def train(algo: str, make_env, steps: int, seed: int, every: int, curve: list, tag: dict):
    if algo == "ppo":
        venv = make_venv(make_env, CFG["n_envs"], seed)
        model = PPO("MlpPolicy", venv, gamma=CFG["gamma"], seed=seed, verbose=0, **CFG["ppo"])
    else:
        venv = make_venv(make_env, 1, seed)
        model = SAC("MlpPolicy", venv, gamma=CFG["gamma"], seed=seed, verbose=0, **CFG["sac"])
    model.learn(total_timesteps=steps, callback=Curve(venv, make_env, every, curve, tag))
    venv.training = False  # freeze statistics for the final evaluation
    return model, venv


# ---- the three checks ----------------------------------------------------------------------
def run_benchmark(name: str, env_id: str, algo: str, steps: int, every: int) -> None:
    make_env = lambda: gym.make(env_id)  # noqa: E731
    finals, curve = [], []
    for seed in SEEDS:
        model, vn = train(algo, make_env, steps, seed, every, curve, {"check": name, "algo": algo, "seed": seed})
        r = evaluate(model, vn, make_env, EVAL_SEEDS)
        finals.append({"check": name, "algo": algo, "seed": seed, "mean_return": np.mean(r), "min_return": np.min(r)})
        print(f"{name} {algo} seed {seed}: mean return {np.mean(r):.1f} (worst episode {np.min(r):.1f})", flush=True)
    pd.DataFrame(finals).to_csv(OUT / f"{name}_final.csv", index=False)
    pd.DataFrame(curve).to_csv(OUT / f"{name}_curve.csv", index=False)


def run_newsvendor(plan=(("ppo", 100_000, 5_000), ("sac", 30_000, 2_000)), tag: str = "newsvendor") -> None:
    finals, curve = [], []
    best = expected_cost(Q_STAR)
    print(f"newsvendor: q* = {Q_STAR} (critical ratio {CR:.2f}), optimal expected cost {best:.3f}; "
          f"ordering the mean (20) costs {expected_cost(20):.3f}", flush=True)
    for algo, steps, every in plan:
        for seed in SEEDS:
            model, vn = train(algo, newsvendor_env, steps, seed, every, curve, {"check": "newsvendor", "algo": algo, "seed": seed})
            a, _ = model.predict(vn.normalize_obs(np.ones((1, 1), dtype=np.float32)), deterministic=True)
            q = float(newsvendor_env().action(a[0])[0])  # through our ScaleAction, exactly as the env sees it
            finals.append({"check": tag, "algo": algo, "steps": steps, "seed": seed, "q_learned": q, "q_star": Q_STAR,
                           "cost_learned": expected_cost(q), "cost_optimal": best,
                           "cost_gap_pct": 100 * (expected_cost(q) / best - 1)})
            print(f"newsvendor {algo} seed {seed}: order {q:.2f} (q* {Q_STAR}), "
                  f"expected cost +{finals[-1]['cost_gap_pct']:.1f}% over optimal", flush=True)
    pd.DataFrame(finals).to_csv(OUT / f"{tag}_final.csv", index=False)
    pd.DataFrame(curve).to_csv(OUT / f"{tag}_curve.csv", index=False)


def summary() -> None:
    rows = []
    for name, rule, thr in (("cartpole", "mean return >= 475", 475), ("pendulum", "mean return >= -200", -200)):
        f = OUT / f"{name}_final.csv"
        if f.exists():
            d = pd.read_csv(f)
            n = int((d.mean_return >= thr).sum())
            rows.append({"check": name, "algo": d.algo[0], "rule": rule, "per_seed": ", ".join(f"{v:.0f}" for v in d.mean_return),
                         "seeds_passing": f"{n}/5", "PASS": n >= 4})
    for tag in ("newsvendor", "newsvendor_ppo500k"):
        f = OUT / f"{tag}_final.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for algo, g in d.groupby("algo"):
            n = int((abs(g.q_learned - g.q_star) <= 2).sum())
            rows.append({"check": tag, "algo": algo, "rule": f"|q - {Q_STAR}| <= 2",
                         "per_seed": ", ".join(f"{v:.1f}" for v in g.q_learned), "seeds_passing": f"{n}/5", "PASS": n >= 4})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "summary.csv", index=False)
    print(out.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["cartpole", "pendulum", "newsvendor", "newsvendor_ppo500k", "summary"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.check == "cartpole":
        run_benchmark("cartpole", "CartPole-v1", "ppo", 200_000, 10_000)
    elif args.check == "pendulum":
        run_benchmark("pendulum", "Pendulum-v1", "sac", 30_000, 2_000)
    elif args.check == "newsvendor":
        run_newsvendor()
    elif args.check == "newsvendor_ppo500k":
        # Disclosed follow-up after the pre-registered 100k PPO run failed (see ladder_diag.py):
        # same settings, 5x the steps, so PPO's exploration noise has time to shrink.
        run_newsvendor((("ppo", 500_000, 25_000),), tag="newsvendor_ppo500k")
    summary()


if __name__ == "__main__":
    main()
