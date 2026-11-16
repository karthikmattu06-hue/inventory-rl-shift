"""Train one PPO or SAC agent on stationary demand and record its learning curve.

Usage (from the repo root, inside the project's virtual environment)::

    python scripts/train.py --algo ppo --seed 0 --timesteps 1000000
    python scripts/train.py --algo sac --seed 0 --timesteps 300000 --set sac.learning_rate=1e-4

What one run produces, in ``runs/<algo>/<tag>/seed<k>/``:

    model.zip            the trained network (SB3 format)
    vecnormalize.pkl     the observation/reward scaling statistics (MUST travel with the model)
    learning_curve.csv   % of oracle on the tuning seeds every ``eval_every`` steps
    run.json             every setting used, plus timing, so the run can be reproduced

How the pieces fit (read top to bottom)
---------------------------------------
1. ``make_rl_env`` gives an env with [-1, 1] actions and a 13-number observation.
2. ``DummyVecEnv`` runs ``n_envs`` copies in one process (SB3 wants a vectorised env).
3. ``VecNormalize`` keeps a running mean/std of observations and rewards and
   feeds the network standardised numbers.  Without it, raw stock levels
   (~100) and rewards (~30) are on awkward scales and SAC in particular
   struggles.  Its statistics are saved next to the model.
4. The agent trains with discount ``gamma`` (0.99).  Scoring is undiscounted.
5. ``LearningCurveCallback`` pauses every ``eval_every`` steps, plays the 10
   tuning seeds on the RAW environment through the same adapter the final
   evaluation will use, and logs % of oracle.  That makes the learning curve
   directly comparable to the Stage 0 baseline table.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from invshift.envs import M5_TRAINING, m5_windows
from invshift.evaluate import evaluate
from invshift.policies.rl import SB3Policy, env_kwargs, features_from
from invshift.wrappers import make_rl_env

ROOT = Path(__file__).resolve().parents[1]
ALGOS = {"ppo": PPO, "sac": SAC}


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def load_config(rl_path: Path, exp_path: Path, overrides: list[str]) -> dict:
    """Merge configs/rl.yaml, the shared experiment.yaml and ``--set key=value`` overrides."""
    cfg = yaml.safe_load(rl_path.read_text())
    exp = yaml.safe_load(exp_path.read_text())
    cfg["train_regime"] = exp["train_regime"]
    cfg["backlog"] = exp["backlog"]
    for item in overrides:
        key, _, raw = item.partition("=")
        value = yaml.safe_load(raw)  # "1e-4" -> float, "[64,64]" -> list, "auto" -> str
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


def obs_scale_of(cfg: dict) -> float | None:
    """The fixed divisor for observations, or None when running statistics are used."""
    if cfg["obs_norm"] not in ("running", "fixed"):
        raise ValueError(f"obs_norm must be 'running' or 'fixed', got {cfg['obs_norm']!r}")
    return float(cfg["obs_scale"]) if cfg["obs_norm"] == "fixed" else None


def features_of(cfg: dict) -> dict:
    """Everything that changes what the network sees or what its output means.
    Saved in run.json so evaluation rebuilds the same pipeline (policies/rl.py)."""
    return features_from({**cfg, "obs_scale": obs_scale_of(cfg)})


def curve_paths(cfg: dict) -> dict:
    """Demand paths the learning curve is scored on.

    Synthetic training: the training regime on the tuning seeds.  M5 training
    ("m5train", option B): the 10 validation windows (data/m5_val.csv), which
    are from the training period but never in the training pool.  M5 windows
    are replayed exactly, so one seed per window is enough.
    """
    if cfg["train_regime"] in M5_TRAINING:  # m5train -> m5val (10 windows); m5train2 -> m5val2 (100 windows)
        val = M5_TRAINING[cfg["train_regime"]][1]
        return {"regimes": [f"{val}:{k}" for k in range(len(m5_windows(val)))], "seeds": [0]}
    return {"regimes": [cfg["train_regime"]], "seeds": cfg["tuning_seeds"]}


# --------------------------------------------------------------------------
# Learning-curve callback
# --------------------------------------------------------------------------
class LearningCurveCallback(BaseCallback):
    """Every ``eval_every`` env steps: score the current agent on the tuning seeds.

    SB3 calls ``_on_step`` after every environment step across all parallel
    envs; ``self.num_timesteps`` counts total steps.  We evaluate through
    ``SB3Policy`` (deterministic actions, frozen normaliser) so the number we
    log is the same quantity Stage 2 will report.
    """

    def __init__(self, vecnorm: VecNormalize, cfg: dict, out_csv: Path, name: str):
        super().__init__()
        self.vecnorm, self.cfg, self.out_csv, self.name = vecnorm, cfg, out_csv, name
        # Best checkpoint (design review 2026-11-16): whenever the validation score is a new best,
        # save the model together with the normaliser statistics it was trained with.  Ties keep the
        # earliest.  B2 runs are scored by profit ratio, everything else by mean % of oracle.
        self.metric = "profit_ratio" if cfg["train_regime"] == "m5train2" else "pct_of_oracle_mean"
        self.best = {"metric": self.metric, "value": -float("inf"), "timesteps": None}
        self.rows: list[dict] = []
        self.t0 = time.perf_counter()
        self.next_eval = 0

    def _evaluate_now(self) -> dict:
        policy = SB3Policy(self.model, self.vecnorm, name=self.name, features=features_of(self.cfg))
        df = evaluate(
            {self.name: lambda env, seed: policy},
            **curve_paths(self.cfg),
            backlog=self.cfg["backlog"],
            num_periods=self.cfg.get("train_periods"),  # score the curve on episodes as long as the training ones
            verbose=False,
        )
        row = {
            "timesteps": int(self.num_timesteps),
            "pct_of_oracle_mean": float(df["pct_of_oracle"].mean()),
            "pct_of_oracle_std": float(df["pct_of_oracle"].std(ddof=0)),
            "profit_mean": float(df["profit"].mean()),
            # total profit / total oracle profit: the B2 selection metric (robust to near-empty windows)
            "profit_ratio": float(100 * df["profit"].sum() / df["oracle_profit"].sum()),
            "fill_rate_mean": float(df["fill_rate"].mean()),
            "seconds": round(time.perf_counter() - self.t0, 1),
        }
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)  # rewrite each time: safe if the run is killed
        if row[self.metric] > self.best["value"]:
            self.best = {"metric": self.metric, "value": float(row[self.metric]), "timesteps": row["timesteps"]}
            self.model.save(self.out_csv.parent / "best_model.zip")
            self.vecnorm.save(str(self.out_csv.parent / "best_vecnormalize.pkl"))
        if self.verbose:
            print(f"[{row['timesteps']:>8d} steps] {row['pct_of_oracle_mean']:6.1f}% of oracle  ({row['seconds']}s)")
        return row

    def _on_training_start(self) -> None:
        self._evaluate_now()  # point at step 0: what an untrained network scores

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval + self.cfg["eval_every"]:
            self.next_eval = self.num_timesteps
            self._evaluate_now()
        return True  # returning False would stop training

    def _on_training_end(self) -> None:
        if not self.rows or self.rows[-1]["timesteps"] != self.num_timesteps:
            self._evaluate_now()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=sorted(ALGOS), required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed (network init + rollouts)")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--tag", default="default", help="sub-folder name, e.g. the sweep configuration")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--rl-config", default=str(ROOT / "configs" / "rl.yaml"))
    ap.add_argument("--exp-config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = load_config(Path(args.rl_config), Path(args.exp_config), args.set)
    run_dir = Path(args.out) / args.algo / args.tag / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Seeds: numpy/torch for the network, the env seeds for demand paths.  Each
    # parallel env gets a different seed, otherwise all copies see identical customers.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # small networks: one thread per process is fastest on CPU

    def make_one(i: int):
        def _init():
            env = make_rl_env(cfg["train_regime"], backlog=cfg["backlog"], **env_kwargs(features_of(cfg)),
                              demand_randomization=cfg.get("demand_randomization"),
                              num_periods=cfg.get("train_periods"))
            env.reset(seed=10_000 * (args.seed + 1) + i)  # far from tuning/eval seeds
            return Monitor(env)  # records episode returns for SB3's own logs

        return _init

    venv = DummyVecEnv([make_one(i) for i in range(cfg["n_envs"])])
    # obs_norm = "running" (default): standardise observations with running statistics.
    # obs_norm = "fixed" (ablation): observations were already divided by obs_scale in
    # make_rl_env, so VecNormalize only scales rewards.  Reward scaling affects training
    # only; evaluation always scores raw profit.
    venv = VecNormalize(venv, norm_obs=cfg["obs_norm"] == "running", norm_reward=True, gamma=cfg["gamma"])

    hp = dict(cfg[args.algo])
    model = ALGOS[args.algo]("MlpPolicy", venv, seed=args.seed, gamma=cfg["gamma"], verbose=0, device="cpu", **hp)

    name = f"{args.algo}_seed{args.seed}"
    curve = LearningCurveCallback(venv, cfg, run_dir / "learning_curve.csv", name)
    curve.verbose = 0 if args.quiet else 1

    t0 = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=curve)
    wall = time.perf_counter() - t0

    # Save everything needed to reproduce and to evaluate later.
    model.save(run_dir / "model.zip")
    venv.save(str(run_dir / "vecnormalize.pkl"))
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "algo": args.algo,
                "seed": args.seed,
                "timesteps": args.timesteps,
                "max_order": cfg["max_order"],
                "obs_norm": cfg["obs_norm"],
                "obs_scale": obs_scale_of(cfg),
                "features": features_of(cfg),
                "demand_randomization": cfg.get("demand_randomization"),
                "train_periods": cfg.get("train_periods") or 30,
                "gamma": cfg["gamma"],
                "n_envs": cfg["n_envs"],
                "train_regime": cfg["train_regime"],
                "backlog": cfg["backlog"],
                "hyperparameters": hp,
                "tuning_seeds": cfg["tuning_seeds"],
                "final_pct_of_oracle": curve.rows[-1]["pct_of_oracle_mean"],
                "best_checkpoint": curve.best,
                "wall_seconds": round(wall, 1),
            },
            indent=2,
        )
    )
    print(f"done: {name} -> {curve.rows[-1]['pct_of_oracle_mean']:.1f}% of oracle in {wall/60:.1f} min; saved to {run_dir}")


if __name__ == "__main__":
    main()
