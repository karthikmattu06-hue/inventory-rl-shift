"""Run a trained Stable-Baselines3 agent through the same ``Policy`` interface as
the classical rules, so ``invshift.evaluate.evaluate`` can score it.

The catch this file solves
--------------------------
Training wraps the environment three times (trim observation, scale action,
normalise with VecNormalize).  ``evaluate`` runs policies on the *raw*
environment so every policy faces the identical demand path.  So, at
evaluation time, this adapter redoes the three transformations by hand:

    raw 15-number obs --trim--> 13 numbers --VecNormalize stats--> network input
    network output in [-1, 1] --scale--> order sizes in units

The VecNormalize statistics are frozen (``training=False``): we must not let
the test regime's observations update the running mean and variance, or the
agent would quietly adapt to the shift it is supposed to be blind to.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from invshift.policies.base import Policy
from invshift.wrappers import MAX_ORDER, base_rule, combine, extra_features, make_rl_env, trim_observation

ALGOS = {"ppo": PPO, "sac": SAC}


# Settings that change what the network sees or what its output means.  They are
# written to run.json by train.py and read back here, so evaluation always
# rebuilds the pipeline the model was trained with.  Older runs lack the
# Stage 3 keys; the defaults below reproduce their behaviour.
FEATURE_DEFAULTS = {"max_order": MAX_ORDER, "obs_scale": None, "residual_bound": None,
                    "residual_base_obs": True, "demand_history": 1}


def features_from(d: dict) -> dict:
    """Pick the feature settings out of a config or run.json, filling defaults."""
    return {k: (d[k] if d.get(k) is not None else default) for k, default in FEATURE_DEFAULTS.items()}


def env_kwargs(f: dict) -> dict:
    """Feature settings -> keyword arguments for ``make_rl_env``."""
    return {"max_order": f["max_order"], "obs_scale": f["obs_scale"], "residual_bound": f["residual_bound"],
            "residual_base_obs": f["residual_base_obs"], "demand_history": int(f["demand_history"])}


class SB3Policy(Policy):
    """A saved PPO/SAC run (``model.zip`` + ``vecnormalize.pkl``) as a Policy.

    ``act`` receives the RAW 15-number observation (that is what ``evaluate``
    runs on) and rebuilds the training-time input step by step:

        trim -> append (s,S) proposal / demand history -> divide by obs_scale -> VecNormalize

    then turns the network output back into orders: units for plain RL, or
    "(s,S) order + bound x output" for the hybrid.  For the hybrid, the last
    (s,S) order and correction are kept in ``last_base`` / ``last_residual``
    so the deviation report can read them.
    """

    def __init__(self, model, vecnorm: VecNormalize, *, name: str, features: dict | None = None,
                 deterministic: bool = True):
        self.model = model
        self.vecnorm = vecnorm
        self.name = name
        self.f = features_from(features or {})
        self.max_order = float(self.f["max_order"])
        self.obs_scale = self.f["obs_scale"]
        self.bound = self.f["residual_bound"]
        self.deterministic = deterministic
        self.core = None
        self.rule = None
        self.sample_seed = None  # stochastic evaluation only: set per episode by load_rl_policy
        self.last_base = self.last_residual = None

    @classmethod
    def from_run_dir(cls, run_dir: str | Path, *, deterministic: bool = True, clip_obs: float | None = None,
                     checkpoint: str = "final") -> "SB3Policy":
        """Load a finished run from disk (what Stage 2 evaluation uses).

        ``clip_obs`` overrides the normaliser's clipping limit at evaluation
        time.  Passing ``float("inf")`` is the "no clipping" check: the network
        sees how far outside its training range an input really is.  Training
        on stationary demand almost never hit the limit, so this changes only
        what the policy sees under shift, not how it was trained.

        ``checkpoint="best"`` loads the snapshot with the best validation score
        saved during training (best_model.zip with its own normaliser,
        best_vecnormalize.pkl; design review 2026-11-16) instead of the final model.
        """
        run_dir = Path(run_dir)
        meta = json.loads((run_dir / "run.json").read_text())
        f = features_from(meta.get("features", meta))  # Stage 1/2 runs stored the keys at top level
        if checkpoint not in ("final", "best"):
            raise ValueError(f"checkpoint must be 'final' or 'best', got {checkpoint!r}")
        prefix = "best_" if checkpoint == "best" else ""
        model_file = "best_model.zip" if checkpoint == "best" else "model.zip"
        if not (run_dir / model_file).exists():
            raise FileNotFoundError(f"{run_dir / model_file} missing (best checkpoints exist only for runs trained after 2026-11-16)")
        model = ALGOS[meta["algo"]].load(run_dir / model_file, device="cpu")

        # VecNormalize needs *some* vectorised env to attach to; its stats are
        # what we want.  Freeze them and turn reward scaling off (we score raw profit).
        dummy = DummyVecEnv([lambda: make_rl_env("stationary", **env_kwargs(f))])
        vecnorm = VecNormalize.load(str(run_dir / f"{prefix}vecnormalize.pkl"), dummy)
        vecnorm.training = False
        vecnorm.norm_reward = False
        if clip_obs is not None:
            vecnorm.clip_obs = float(clip_obs)
        return cls(model, vecnorm, name=f"{meta['algo']}_seed{meta['seed']}", features=f, deterministic=deterministic)

    def reset(self, env) -> None:
        """Called by run_episode after env.reset(): bind to this episode's simulator."""
        self.core = env.unwrapped
        self.rule = base_rule(env) if self.bound else None
        if not self.deterministic and self.sample_seed is not None:
            torch.manual_seed(self.sample_seed)  # same exploration noise every time this episode is replayed

    def network_input(self, obs: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw 15-number observation -> (exactly what the network saw in training, (s,S) order or None).

        Call once per period: for the hybrid it asks the (s,S) rule for this
        period's order, as the training wrapper does.
        """
        base = np.asarray(self.rule.act(obs, t), dtype=np.float64) if self.bound else None
        x = trim_observation(np.asarray(obs, dtype=np.float32))
        extra = extra_features(self.core, base_order=base if self.f["residual_base_obs"] else None,
                               demand_history=int(self.f["demand_history"]))
        x = np.concatenate([x, extra.astype(np.float32)])
        if self.obs_scale:
            x = x / self.obs_scale  # fixed-scale runs: same division as ScaleObservation
        return self.vecnorm.normalize_obs(x), base  # running-statistics runs: same scaling as training

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        x, base = self.network_input(obs, t)
        a, _ = self.model.predict(x, deterministic=self.deterministic)
        if self.bound:
            order = combine(base, a, self.bound, self.core.action_space.high)
            self.last_base, self.last_residual = base, order - base
            return order
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)  # float64, exactly as ScaleAction computes it
        return (a + 1.0) / 2.0 * self.max_order  # [-1, 1] -> units


def load_rl_policy(run_dir: str | Path, *, clip_obs: float | None = None, stochastic: bool = False,
                   checkpoint: str = "final"):
    """Factory with the ``(env, seed) -> Policy`` signature ``evaluate`` expects.

    The model is loaded once and reused across regimes and seeds; per-episode
    state (the simulator handle and the hybrid's (s,S) rule) is rebuilt in
    ``reset``, which run_episode calls at the start of every episode.
    """
    policy = SB3Policy.from_run_dir(run_dir, clip_obs=clip_obs, deterministic=not stochastic, checkpoint=checkpoint)

    def factory(env, seed):
        policy.sample_seed = int(seed)  # only used when stochastic
        return policy

    return factory
