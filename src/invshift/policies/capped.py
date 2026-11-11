"""Capped base-stock: the lost-sales heuristic (Xin, Operations Research 69(1):61-70, 2021).

Why this policy
---------------
Under BACKLOG an order-up-to rule is the classic optimal structure.  Under LOST
SALES it is not: Zipkin (Operations Research 56(5), 2008) found the standard
base-stock policy "performs badly".  Xin (2021) studied a two-parameter family,
"a base-stock level and an order cap", that combines base-stock with the
constant-order policy (order the same amount every period) and reports
"superior performance in general".  It is the strongest simple lost-sales
heuristic we can add without building a specialised solver.

Those results are for a single stocking point.  Our chain has three stocking
points in series, so we apply the idea to each stage using ECHELON stock,
the standard way order-up-to rules are run in serial chains:

    echelon position of stage n = stock on hand + in transit at stage n AND
                                  at every stage downstream of it, minus backlog
    target S_n  = level x (mean demand per period) x (echelon lead time + 1)
    order_n     = min( max(0, S_n - echelon position), cap x mean demand )

The echelon lead time is the total time from stage n's supplier to the
customer: 4 periods for the retailer, 8 for the distributor (4 + 4) and 8 for
the factory (its own supply arrives at once, then 4 + 4 downstream).  Using
echelon lead times avoids the flaw found in Stage 0, where the benchmark's
base-stock rule gave the factory a target based on its own zero lead time and
starved the chain.

"Mean demand" is the same blind estimate (average of the last 5 periods) the
(s,S) rule uses, so the comparison with (s,S) and with RL is fair: no policy
is told the true demand mean.

Two parameters, tuned on stationary demand only (scripts/tune_capped.py):
    level  scales the targets (it absorbs safety stock)
    cap    limits any single order to cap x mean demand (inf = plain echelon base-stock)
"""

from __future__ import annotations

import numpy as np

from invshift.policies.classical import _OrderUpToBase


class CappedBaseStockPolicy(_OrderUpToBase):
    name = "capped_bs"

    def __init__(self, env, *, level: float = 1.0, cap: float = float("inf"), blind: bool = True):
        super().__init__(env, blind=blind)
        self.level, self.cap = float(level), float(cap)
        # Echelon lead time = this stage's own supply lead time + those of every stage below it.
        # main_nodes is sorted [retailer, distributor, factory], i.e. starting at the customer.
        self.echelon_L, downstream_L = {}, 0
        for n in self.main_nodes:
            downstream_L += self.max_L[n]
            self.echelon_L[n] = downstream_L
        # The factory's own lead time is 0, so its echelon lead time equals the distributor's (8).

    def echelon_position(self, node: int, t: int) -> tuple[float, list]:
        """Sum of inventory positions of this stage and all stages downstream (backlog counted once)."""
        total, incoming = 0.0, []
        for m in self.main_nodes:
            pos, inc = self.inventory_position(m, t)
            total += pos
            if m == node:
                incoming = inc
                break
        return total, incoming

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        actions = np.zeros(len(self.env.network.reorder_links))
        if t >= self.env.num_periods:
            return actions
        mu, _ = self.demand_stats(t)
        for node in self.main_nodes:
            position, incoming = self.echelon_position(node, t)
            target = self.level * mu * (self.echelon_L[node] + 1)
            qty = min(max(0.0, target - position), self.cap * mu)
            self.place(qty, incoming, actions)
        return self.finish(actions)
