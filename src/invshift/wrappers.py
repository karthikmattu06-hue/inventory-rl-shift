"""Two small wrappers that make Serial-v0 trainable by an RL agent.

Why wrappers at all?
--------------------
The raw environment is built for planners, not neural networks:

* Its action space is 0..3200 units per link, while sensible orders are
  20..100.  A fresh network outputs numbers near zero on a [-1, 1] scale; if
  we handed those to the simulator unscaled, every early order would be
  almost nothing and the agent would learn from a pile of stock-outs.
* Its observation carries the period index ``t`` and a constant column.
  Episodes end because time runs out (Gymnasium calls this *truncation*),
  so the learner treats the supply chain as if it keeps going.  In that
  view ``t`` says nothing useful, and in the 100-period test regime it takes
  values the agent never saw in training.  Dropping it is the simplest
  honest choice; the classical rules do not know the horizon either.

Neither wrapper changes the simulator's economics, so a classical rule run
through the wrapped environment earns exactly the same profit as before.
``tests/test_stage1.py`` checks that.

Reading order for the two classes: ``ScaleAction`` first (actions), then
``TrimObservation`` (observations).  ``make_rl_env`` stacks them.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from invshift.envs import make_env

# Largest order the agent may place on one link per period.  The oracle's
# largest order across all six regimes is 90 (seasonal) and the factory can
# make at most 100 per period, so 100 never binds a sensible policy.
MAX_ORDER = 100.0

# Observation columns we drop: [13] period index t, [14] constant "sentiment".
DROP_OBS = (13, 14)


class ScaleAction(gym.ActionWrapper):
    """Map the network's [-1, 1] output to an order size in [0, max_order].

    The policy sees ``Box(-1, 1, (3,))``; the simulator still receives units.
    ``-1`` means "order nothing", ``+1`` means "order max_order".  SB3's PPO
    and SAC both expect a symmetric box like this (SAC's tanh output is
    literally in [-1, 1]), which is why we do not use [0, 1].
    """

    def __init__(self, env: gym.Env, max_order: float = MAX_ORDER):
        super().__init__(env)
        self.max_order = float(max_order)
        n = env.action_space.shape[0]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def action(self, action: np.ndarray) -> np.ndarray:
        # Clip first: a Gaussian policy (PPO) can sample slightly outside [-1, 1].
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return (a + 1.0) / 2.0 * self.max_order  # -1 -> 0 units, +1 -> max_order units


class TrimObservation(gym.ObservationWrapper):
    """Remove the period index and the constant column from the 15-number observation.

    What remains (13 numbers): last demand, backlog, on-hand stock at the three
    stages, and the two 4-slot pipelines of goods in transit.  Everything the
    agent needs to decide an order, nothing that depends on the calendar.
    """

    def __init__(self, env: gym.Env, drop: tuple[int, ...] = DROP_OBS):
        super().__init__(env)
        full = env.observation_space
        self.keep = np.array([i for i in range(full.shape[0]) if i not in drop])
        self.observation_space = gym.spaces.Box(
            low=full.low[self.keep], high=full.high[self.keep], dtype=full.dtype
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return obs[self.keep]


class ScaleObservation(gym.ObservationWrapper):
    """Divide every observation by one fixed constant (the "fixed-scale" ablation).

    The default pipeline standardises observations with running statistics
    learned on stationary demand (VecNormalize).  Under a demand shift those
    statistics no longer fit: a backlog that was rare in training becomes 40+
    standard deviations "large" and is clipped.  Dividing by a constant chosen
    from the problem itself (the order cap, 100 units) gives the network inputs
    of a sensible size without learning anything from the training data, so
    nothing about the input depends on which regime the agent was trained on.
    """

    def __init__(self, env: gym.Env, scale: float):
        super().__init__(env)
        self.scale = float(scale)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(low=sp.low / self.scale, high=sp.high / self.scale, dtype=sp.dtype)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return obs / self.scale


def trim_observation(obs: np.ndarray, drop: tuple[int, ...] = DROP_OBS) -> np.ndarray:
    """Same trimming as ``TrimObservation`` but for a bare array (used when a saved
    agent is evaluated through the *raw* environment, see ``policies/rl.py``)."""
    keep = [i for i in range(obs.shape[-1]) if i not in drop]
    return obs[..., keep]


def make_rl_env(
    regime: str = "stationary",
    *,
    backlog: bool = True,
    num_periods: int | None = None,
    max_order: float = MAX_ORDER,
    obs_scale: float | None = None,
) -> gym.Env:
    """The environment an RL agent trains on: ``make_env`` plus the wrappers.

    Order matters only for readability here (the wrappers touch different
    things).  By default observations are left in units and standardised later
    by SB3's ``VecNormalize`` in ``scripts/train.py``, because its running
    statistics must be saved with the model.  With ``obs_scale`` set (the
    fixed-scale ablation), observations are divided by that constant here
    instead, and train.py turns VecNormalize's observation part off.
    """
    env = make_env(regime, backlog=backlog, num_periods=num_periods)
    env = TrimObservation(ScaleAction(env, max_order=max_order))
    return ScaleObservation(env, obs_scale) if obs_scale else env
