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
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from invshift.policies.base import Policy
from invshift.wrappers import MAX_ORDER, make_rl_env, trim_observation

ALGOS = {"ppo": PPO, "sac": SAC}


class SB3Policy(Policy):
    """A saved PPO/SAC run (``model.zip`` + ``vecnormalize.pkl``) as a Policy."""

    def __init__(self, model, vecnorm: VecNormalize, *, name: str, max_order: float = MAX_ORDER,
                 obs_scale: float | None = None, deterministic: bool = True):
        self.model = model
        self.vecnorm = vecnorm
        self.name = name
        self.max_order = float(max_order)
        self.obs_scale = obs_scale  # set only for the fixed-scale ablation
        self.deterministic = deterministic

    @classmethod
    def from_run_dir(cls, run_dir: str | Path, *, deterministic: bool = True, clip_obs: float | None = None) -> "SB3Policy":
        """Load a finished run from disk (what Stage 2 evaluation uses).

        ``clip_obs`` overrides the normaliser's clipping limit at evaluation
        time.  Passing ``float("inf")`` is the "no clipping" check: the network
        sees how far outside its training range an input really is.  Training
        on stationary demand almost never hit the limit, so this changes only
        what the policy sees under shift, not how it was trained.
        """
        run_dir = Path(run_dir)
        meta = json.loads((run_dir / "run.json").read_text())
        max_order = float(meta.get("max_order", MAX_ORDER))
        obs_scale = meta.get("obs_scale")  # absent in runs made before the ablation existed
        model = ALGOS[meta["algo"]].load(run_dir / "model.zip", device="cpu")

        # VecNormalize needs *some* vectorised env to attach to; its stats are
        # what we want.  Freeze them and turn reward scaling off (we score raw profit).
        dummy = DummyVecEnv([lambda: make_rl_env("stationary", max_order=max_order, obs_scale=obs_scale)])
        vecnorm = VecNormalize.load(str(run_dir / "vecnormalize.pkl"), dummy)
        vecnorm.training = False
        vecnorm.norm_reward = False
        if clip_obs is not None:
            vecnorm.clip_obs = float(clip_obs)
        return cls(model, vecnorm, name=f"{meta['algo']}_seed{meta['seed']}", max_order=max_order,
                   obs_scale=obs_scale, deterministic=deterministic)

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        x = trim_observation(np.asarray(obs, dtype=np.float32))
        if self.obs_scale:
            x = x / self.obs_scale  # fixed-scale runs: same division as ScaleObservation
        x = self.vecnorm.normalize_obs(x)  # running-statistics runs: same scaling as training (no-op if norm_obs is off)
        a, _ = self.model.predict(x, deterministic=self.deterministic)
        a = np.clip(a, -1.0, 1.0)
        return (a + 1.0) / 2.0 * self.max_order  # [-1, 1] -> units, as ScaleAction does


def load_rl_policy(run_dir: str | Path, *, clip_obs: float | None = None):
    """Factory with the ``(env, seed) -> Policy`` signature ``evaluate`` expects.

    The model is loaded once and reused across regimes and seeds; the policy
    itself carries no episode state, so sharing it is safe.
    """
    policy = SB3Policy.from_run_dir(run_dir, clip_obs=clip_obs)
    return lambda env, seed: policy
