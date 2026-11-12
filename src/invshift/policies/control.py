"""Control policy for the Stage 3 hybrid: (s,S) plus a fixed extra order, no learning.

Why it exists
-------------
The hybrid (``residual5``) turned out to order about 3.4 units per link per
period MORE than (s,S) on stationary demand.  Holding extra stock helps
whenever demand rises (trend, shock) and costs when it does not, which is the
pattern the hybrid shows.  So before we credit learning with the hybrid's
robustness, we compare it against the dumbest policy that also holds extra
stock: take the (s,S) order and add the same fixed number of units on every
link, every period.  If the hybrid beats the matching offset, the learned,
state-dependent correction is doing real work; if not, "extra stock" explains
the result.
"""

from __future__ import annotations

import numpy as np

from invshift.policies.base import Policy
from invshift.policies.classical import SSPolicy


class OffsetSSPolicy(Policy):
    """Blind (s,S) order + ``offset`` units on every link, every period (never below 0)."""

    def __init__(self, env, offset: float, service_level: float = 0.95):
        self.inner = SSPolicy(env, blind=True, service_level=service_level)
        self.offset = float(offset)
        self.high = env.unwrapped.action_space.high
        self.name = f"sS_plus{offset:g}"

    def reset(self, env) -> None:
        self.inner.reset(env)

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        base = np.asarray(self.inner.act(obs, t), dtype=np.float64)
        if t >= self.inner.env.num_periods:
            return base  # episode over: nothing to add
        return np.clip(base + self.offset, 0.0, self.high)
