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


# --------------------------------------------------------------------------
# Stage 3: the residual hybrid and the demand-history observation
# --------------------------------------------------------------------------
def base_rule(env):
    """The rule the hybrid corrects: the blind (s,S) policy, fresh for each episode.

    Imported here, not at module top, to avoid a circular import
    (policies.rl imports this module).
    """
    from invshift.policies import SSPolicy

    rule = SSPolicy(env, blind=True)
    rule.reset(env)
    return rule


class ResidualOrders(gym.Wrapper):
    """Hybrid policy: order = (s,S) order + a bounded learned correction.

    The agent outputs three numbers in [-1, 1]; each is multiplied by ``bound``
    (units) and added to the (s,S) order on that link.  An untrained network
    outputs values near 0, so the hybrid starts out behaving like (s,S), and
    the bound caps how far learning can ever move it (Prof. Baheri's
    "keep the residual correction honest").

    Timing matters.  The (s,S) order for period t is computed once, right after
    the observation for period t exists (at reset, and at the end of each
    step), and cached as ``base_order``.  The next ``step`` uses that cached
    order, and ``ExtraFeatures`` shows the same numbers to the agent, so the
    agent sees exactly the order it is correcting.

    ``info["residual"]`` (units actually added after clipping at 0) is what the
    deviation report summarises.
    """

    def __init__(self, env: gym.Env, bound: float):
        super().__init__(env)
        self.bound = float(bound)
        n = env.action_space.shape[0]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self.base_order = np.zeros(n)
        self._rule = None
        self._high = env.action_space.high.copy()

    def _next_base(self, obs) -> np.ndarray:
        core = self.env.unwrapped
        return np.asarray(self._rule.act(obs, core.period), dtype=np.float64)  # zeros once the episode is over

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._rule = base_rule(self.env)
        self.base_order = self._next_base(obs)
        return obs, info

    def step(self, action):
        order = combine(self.base_order, action, self.bound, self._high)
        residual = order - self.base_order
        obs, reward, terminated, truncated, info = self.env.step(order)
        info = dict(info, base_order=self.base_order.copy(), residual=residual)
        self.base_order = self._next_base(obs)
        return obs, reward, terminated, truncated, info


def combine(base: np.ndarray, action: np.ndarray, bound: float, high) -> np.ndarray:
    """(s,S) order + bound * action, kept within [0, the simulator's cap].  Shared by the
    wrapper (training) and the adapter (evaluation) so both apply the identical rule."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    return np.clip(base + bound * a, 0.0, high)


def extra_features(core, *, base_order: np.ndarray | None, demand_history: int) -> np.ndarray:
    """Numbers appended to the 13-number observation (empty when neither option is on).

    * ``base_order`` (hybrid only): the three orders (s,S) proposes this period.
    * ``demand_history = k`` (k >= 2): the k-1 demands before last period's,
      most recent first.  The observation already holds last period's demand
      (obs[0] = D[t-1]), so k = 5 gives the agent the same 5 periods of demand
      the blind (s,S) rule averages over.  Periods before the start count as 0,
      as in the simulator's own first observation.

    Used by ``ExtraFeatures`` during training and by the adapter during
    evaluation, so both build the identical vector.
    """
    parts = []
    if base_order is not None:
        parts.append(np.asarray(base_order, dtype=np.float32))
    if demand_history and demand_history > 1:
        t = core.period
        past = [core.D[t - j, 0] if t - j >= 0 else 0.0 for j in range(2, demand_history + 1)]  # D[t-2] ... D[t-k]
        parts.append(np.asarray(past, dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class ExtraFeatures(gym.ObservationWrapper):
    """Append ``extra_features`` to the trimmed observation."""

    def __init__(self, env: gym.Env, *, base_obs: bool, demand_history: int):
        super().__init__(env)
        self.base_obs, self.demand_history = base_obs, demand_history
        n_extra = (3 if base_obs else 0) + max(demand_history - 1, 0)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([sp.low, np.zeros(n_extra)]).astype(sp.dtype),
            high=np.concatenate([sp.high, np.full(n_extra, np.inf)]).astype(sp.dtype),
            dtype=sp.dtype,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.get_wrapper_attr("base_order") if self.base_obs else None
        extra = extra_features(self.env.unwrapped, base_order=base, demand_history=self.demand_history)
        return np.concatenate([obs, extra.astype(obs.dtype)])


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
    residual_bound: float | None = None,
    residual_base_obs: bool = True,
    demand_history: int = 1,
) -> gym.Env:
    """The environment an RL agent trains on: ``make_env`` plus the wrappers.

    Actions: ``ScaleAction`` ([-1, 1] -> 0..max_order units) for plain RL, or
    ``ResidualOrders`` ((s,S) order + bound * [-1, 1]) for the hybrid.

    Observations: the 13-number trimmed observation, then (optionally) the
    (s,S) proposal and the demand history from ``extra_features``, then
    (optionally) division by ``obs_scale``.  By default the result is
    standardised later by SB3's ``VecNormalize`` in ``scripts/train.py``,
    because its running statistics must be saved with the model.

    The adapter in ``policies/rl.py`` rebuilds exactly this pipeline from a raw
    observation at evaluation time; ``tests/test_stage3.py`` checks they match.
    """
    env = make_env(regime, backlog=backlog, num_periods=num_periods)
    if residual_bound:
        env = TrimObservation(ResidualOrders(env, residual_bound))
        base_obs = residual_base_obs
    else:
        env = TrimObservation(ScaleAction(env, max_order=max_order))
        base_obs = False
    if base_obs or demand_history > 1:
        env = ExtraFeatures(env, base_obs=base_obs, demand_history=demand_history)
    return ScaleObservation(env, obs_scale) if obs_scale else env
