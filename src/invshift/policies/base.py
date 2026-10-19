"""The one interface every policy in this project implements.

A policy is anything that, given the current observation and period index,
returns an order quantity for each reorder link.  Classical rules, the oracle
and trained RL agents all fit this shape, so the evaluation code never has to
know which kind it is talking to.

Some classical rules peek at simulator internals (realised demand history,
pipeline stock) rather than the 15-number observation.  That is deliberate:
they are the "textbook planner" baseline, and the planner has those records.
RL agents must work from the observation alone.
"""

from __future__ import annotations

import numpy as np


class Policy:
    """Base class.  Subclasses set ``name`` and implement ``act``."""

    name: str = "policy"

    def reset(self, env) -> None:  # called once per episode, after env.reset()
        pass

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(Policy):
    """Orders a uniformly random quantity on every link.  A sanity floor, nothing more."""

    name = "random"

    def __init__(self, env, seed: int = 0):
        self.space = env.action_space
        self.space.seed(seed)

    def act(self, obs, t):
        return self.space.sample()


class ZeroPolicy(Policy):
    """Never orders anything.  Shows what the starting stock alone is worth."""

    name = "zero"

    def __init__(self, env):
        self.n = env.action_space.shape[0]

    def act(self, obs, t):
        return np.zeros(self.n)


class ConstantPolicy(Policy):
    """Orders the same fixed quantity on every link every period.

    With the quantity set to the mean demand (20) this is the "learned
    nothing" floor for RL: it needs no learning at all yet scores about 74%
    of the oracle on stationary demand.  An RL agent that cannot beat it has
    not learned anything useful.
    """

    name = "constant"

    def __init__(self, env, quantity: float = 20.0):
        self.n = env.action_space.shape[0]
        self.quantity = float(quantity)
        self.name = f"constant{int(quantity)}"

    def act(self, obs, t):
        return np.full(self.n, self.quantity)
