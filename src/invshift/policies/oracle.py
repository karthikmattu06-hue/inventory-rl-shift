"""Clairvoyant oracle: the best possible profit if you knew every future demand.

Why we need it
--------------
Raw profit numbers are hard to compare across demand regimes (a shock regime
has twice the customers, so everyone earns more).  Dividing by the oracle's
profit on the *same demand path* gives "% of oracle", a 0-100 score that means
the same thing in every regime.  The oracle is not a policy anyone could run
in practice; it is the ceiling of the measuring stick.

How it works
------------
1. Replay the episode once with zero orders just to record the demand path
   the seed will produce (the simulator draws demand independently of orders
   when goodwill is off).
2. Write the whole 30-period supply chain as a linear programme: variables are
   order flows, sales, stock and backlog per period; constraints are the same
   stock-balance rules the simulator applies; objective is total profit.
3. Solve it with the CBC solver bundled with ``pulp`` and play back the orders.

Vendored, lightly reformatted, from the gym-invmgmt paper repository
(r2barati/gym-invmgmt-paper, agents/oracle.py, MIT licence, (c) 2026 Reza
Barati).  Kept identical in logic so that our oracle values equal Table 4.
Only the exogenous-demand branch is included (goodwill is off in this project).
"""

from __future__ import annotations

import copy
import logging

import numpy as np
import pulp

from gym_invmgmt.core_env import CoreEnv
from invshift.policies.base import Policy


class _OracleLP:
    def __init__(self, env: CoreEnv, known_demand: dict, horizon: int):
        self.env, self.H, self.known = env, horizon, known_demand
        g = env.graph
        self.L = {e: int(g.edges[e].get("L", 0)) for e in g.edges()}
        self.p = {e: g.edges[e].get("p", 0.0) for e in g.edges()}
        self.g = {e: g.edges[e].get("g", 0.0) for e in g.edges()}
        self.b = {e: g.edges[e].get("b", 0.0) for e in g.edges()}
        self.h = {n: g.nodes[n].get("h", 0.0) for n in g.nodes()}
        self.o = {n: g.nodes[n].get("o", 0.0) for n in g.nodes()}
        self.v = {n: g.nodes[n].get("v", 1.0) for n in g.nodes()}
        self.C = {n: g.nodes[n].get("C", 1e9) for n in g.nodes()}
        net = env.network
        self.main = sorted(n for n in g.nodes() if n not in net.market and n not in net.rawmat)

    def solve(self) -> list[np.ndarray] | None:
        env, net, T = self.env, self.env.network, range(self.H)
        prob = pulp.LpProblem("oracle", pulp.LpMaximize)
        flow = pulp.LpVariable.dicts("Flow", ((t, u, w) for t in T for (u, w) in net.reorder_links), lowBound=0)
        sales = pulp.LpVariable.dicts("Sales", ((t, u, w) for t in T for (u, w) in net.retail_links), lowBound=0)
        inv = pulp.LpVariable.dicts("Inv", ((t, n) for t in T for n in self.main), lowBound=0)
        back = pulp.LpVariable.dicts("Backlog", ((t, u, w) for t in T for (u, w) in net.retail_links), lowBound=0)
        has_K = any(env.graph.edges[e].get("K", 0.0) > 0 for e in net.reorder_links)
        if has_K:
            setup = pulp.LpVariable.dicts("Setup", ((t, u, w) for t in T for (u, w) in net.reorder_links), cat="Binary")

        for t in T:
            if has_K:
                for u, w in net.reorder_links:
                    prob += flow[(t, u, w)] <= env.graph.nodes.get(u, {}).get("C", 1e6) * setup[(t, u, w)]
            for n in self.main:
                arriving = sum(
                    flow[(t - self.L[(k, n)], k, n)] for k in env.graph.predecessors(n) if t - self.L[(k, n)] >= 0
                )
                leaving = 0
                for k in env.graph.successors(n):
                    if (n, k) in net.retail_links:
                        leaving += sales[(t, n, k)]
                    elif (n, k) in net.reorder_links:
                        leaving += flow[(t, n, k)]
                prev = env.graph.nodes[n].get("I0", 0) if t == 0 else inv[(t - 1, n)]
                nu = self.v[n]
                if n in net.retail:
                    prob += inv[(t, n)] == prev + arriving - leaving
                    prob += leaving <= prev + arriving  # retailer sells after arrivals land
                else:
                    prob += inv[(t, n)] == prev + arriving - (1.0 / nu) * leaving
                    prob += (1.0 / nu) * leaving <= prev  # upstream ships before arrivals land
                if n in net.factory:
                    prob += (
                        pulp.lpSum(flow[(t, n, k)] for k in env.graph.successors(n) if (n, k) in net.reorder_links)
                        <= self.C[n]
                    )
            for r, m in net.retail_links:
                d = self.known[(r, m)][t]
                if env.backlog:
                    prev_b = 0 if t == 0 else back[(t - 1, r, m)]
                    prob += sales[(t, r, m)] <= d + prev_b
                    prob += back[(t, r, m)] == prev_b + d - sales[(t, r, m)]
                else:
                    prob += sales[(t, r, m)] <= d
                    prob += back[(t, r, m)] == d - sales[(t, r, m)]

        total, a = 0, env.alpha
        for t in T:
            period = 0
            for r, m in net.retail_links:
                period += self.p[(r, m)] * sales[(t, r, m)] - self.b[(r, m)] * back[(t, r, m)]
            for src, dst in net.reorder_links:
                f = flow[(t, src, dst)]
                if src in self.main:
                    period += self.p[(src, dst)] * f
                if dst in self.main:
                    period -= self.p[(src, dst)] * f
                if has_K and env.graph.edges[(src, dst)].get("K", 0.0) > 0:
                    period -= env.graph.edges[(src, dst)]["K"] * setup[(t, src, dst)]
                if src in net.factory:
                    period -= (self.o[src] / self.v[src]) * f
            for n in self.main:
                period -= self.h[n] * inv[(t, n)]
            total += (a**t) * period
        for t in T:  # in-transit holding cost g per period of travel
            for src, dst in net.reorder_links:
                if dst in self.main and self.L[(src, dst)] > 0 and self.g[(src, dst)] > 0:
                    for k in range(self.L[(src, dst)]):
                        if t + k < self.H:
                            total -= (a ** (t + k)) * self.g[(src, dst)] * flow[(t, src, dst)]
        prob += total
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if prob.status != 1:
            logging.error("Oracle LP did not solve to optimality")
            return None
        return [np.array([max(0.0, pulp.value(flow[(t, u, w)])) for (u, w) in net.reorder_links]) for t in T]


class OraclePolicy(Policy):
    """Plays the LP-optimal orders for the demand path that ``seed`` will produce."""

    name = "oracle"

    def __init__(self, env, seed: int):
        core = env.unwrapped
        kwargs = copy.deepcopy(core.env_kwargs)
        kwargs.setdefault("demand_config", core.demand_engine.config)
        kwargs.pop("render_mode", None)
        # Step 1: a probe copy of the env records the demand path for this seed.
        probe = CoreEnv(**kwargs)
        # Our heavy-tailed regime swaps the demand sampler on the graph edge; copy that too.
        for edge in core.network.retail_links:
            probe.graph.edges[edge]["demand_dist"] = core.graph.edges[edge]["demand_dist"]
            probe.graph.edges[edge]["dist_param"] = core.graph.edges[edge].get("dist_param")
            if callable(probe.graph.edges[edge]["demand_dist"]) and hasattr(
                probe.graph.edges[edge]["demand_dist"], "engine"
            ):
                sampler = copy.copy(probe.graph.edges[edge]["demand_dist"])
                sampler.engine = probe.demand_engine
                probe.graph.edges[edge]["demand_dist"] = sampler
        probe.reset(seed=seed)
        for _ in range(core.num_periods):
            probe.step(np.zeros(probe.action_space.shape))
        demand = {e: probe.D[:, i].copy() for i, e in enumerate(probe.network.retail_links)}
        # Step 2-3: solve and store the plan.
        plan = _OracleLP(probe, demand, core.num_periods).solve()
        self._plan = plan if plan is not None else [np.zeros(core.action_space.shape)] * core.num_periods

    def act(self, obs, t):
        return self._plan[t] if t < len(self._plan) else np.zeros_like(self._plan[0])
