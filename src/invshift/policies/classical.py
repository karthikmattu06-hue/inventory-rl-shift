"""Classical (textbook) replenishment rules: base-stock and (s,S).

Why these two?
--------------
They are what a real planner would use without any machine learning, so they
are the bar every RL policy has to clear.  Both are "order-up-to" rules: look
at how much stock you effectively have, compare with a target, order the gap.

Vocabulary (one line each)
--------------------------
inventory position  = on-hand stock + stock already ordered but still in
                      transit - customers waiting in backlog.  It is "what I
                      will have once everything arrives, minus what I owe".
lead-time demand    = how much customers will buy while an order is on its way
                      (plus the current period).  With lead time L and mean
                      demand mu per period, the mean is mu*(L+1).
critical ratio (CR) = b / (b + h): the probability of covering demand that
                      balances the cost of a stock-out (b) against the cost
                      of holding one extra unit (h).  Higher penalty -> hold more.
base-stock level S  = target inventory position = mean lead-time demand +
                      safety stock, where safety stock = z(CR) * std of
                      lead-time demand (normal approximation).

Base-stock ("newsvendor") rule:  every period, order  max(0, S - position).
(s,S) rule:  only order when position drops below a trigger point s, and then
             order back up to S = s + EOQ.  EOQ (economic order quantity) is
             the batch size that balances fixed ordering cost against holding
             cost; it makes the rule order in lumps instead of every period.

"Blind" vs "informed"
---------------------
Blind  = the rule only sees past demand (5-period moving average).  This is
         the fair comparison against RL, which also only sees history.
Informed = the rule is told the true demand mean for every future period.
         Not realistic; used only as a diagnostic in the benchmark paper.

These implementations follow the logic of the gym-invmgmt paper's heuristic
agents (Barati & Hu 2026, MIT licence) so that results match their Table 4
exactly; see tests/test_classical_match_paper.py.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from invshift.policies.base import Policy


class _OrderUpToBase(Policy):
    """Shared machinery: demand estimates, inventory position, order placement."""

    name = "order-up-to"

    def __init__(self, env, *, blind: bool = True):
        self.env = env.unwrapped
        self.blind = blind
        net = self.env.network
        # Nodes that hold stock and place orders: retailer(1), distributor(2), factory(3).
        self.main_nodes = sorted(n for n in self.env.graph.nodes if n not in net.market and n not in net.rawmat)
        # Before any demand has been seen, guess the mean from the retailer's
        # starting stock spread over (longest lead time + 1) periods.
        max_L = max((self.env.graph.edges[e].get("L", 0) for e in net.reorder_links), default=0)
        start_inv = sum(self.env.graph.nodes[n].get("I0", 100) for n in net.retail)
        self.prior_mu = (start_inv / max(len(net.retail), 1)) / (max_L + 1) or 20.0
        # Longest incoming lead time per node (the retailer's is 4, factory's is 0).
        self.max_L = {
            n: max((self.env.graph.edges[e]["L"] for e in net.reorder_links if e[1] == n), default=0)
            for n in self.main_nodes
        }

    # -- demand estimates -------------------------------------------------
    def demand_stats(self, t: int) -> tuple[float, float]:
        """Mean and std of demand per period, as the rule believes them at period t."""
        eng = self.env.demand_engine
        if not self.blind:
            mu = eng.get_current_mu(t)
            return mu, max(np.sqrt(mu) * getattr(eng, "noise_scale", 1.0), 1.0)
        if t == 0:
            return self.prior_mu, max(np.sqrt(self.prior_mu), 1.0)
        recent = self.env.D[max(0, t - 5) : t]  # last <=5 periods of realised demand
        mu = float(np.mean(recent))
        sigma = float(np.mean(np.std(recent, axis=0, ddof=1))) if recent.shape[0] >= 3 else np.sqrt(mu)
        return mu, max(sigma, 1.0)

    def lead_time_demand(self, t: int, L: int) -> tuple[float, float]:
        """Mean and std of total demand over the next L+1 periods."""
        if not self.blind:
            eng = self.env.demand_engine
            mus = [eng.get_current_mu(t + k) for k in range(L + 1)]
            var = sum((np.sqrt(m) * getattr(eng, "noise_scale", 1.0)) ** 2 if m > 0 else 1.0 for m in mus)
            return float(sum(mus)), float(np.sqrt(var))
        mu, sigma = self.demand_stats(t)
        return mu * (L + 1), sigma * np.sqrt(L + 1)

    # -- stock accounting ---------------------------------------------------
    def inventory_position(self, node: int, t: int) -> tuple[float, list[tuple[int, tuple]]]:
        """on-hand + in-transit - backlog, plus the list of (action index, edge) feeding this node."""
        net = self.env.network
        on_hand = self.env.X[t, net.node_map[node]]
        in_transit, incoming = 0.0, []
        for i, edge in enumerate(net.reorder_links):
            if edge[1] == node:
                in_transit += self.env.Y[t, i]
                incoming.append((i, edge))
        backlog = 0.0
        if self.env.backlog and node in net.retail and t > 0:
            for k in self.env.graph.successors(node):
                if (node, k) in net.retail_map:
                    backlog += self.env.U[t - 1, net.retail_map[(node, k)]]
        return on_hand + in_transit - backlog, incoming

    def place(self, qty: float, incoming, actions: np.ndarray) -> None:
        """Write an order of ``qty`` onto the node's incoming link(s)."""
        if qty <= 0 or not incoming:
            return
        if len(incoming) == 1:
            actions[incoming[0][0]] = qty
            return
        # Several suppliers (not the case in Serial-v0): split by cost and speed.
        scores = [
            1.0 / (1.0 + self.env.graph.edges[e].get("p", 0.0) + 0.1 * self.env.graph.edges[e].get("L", 0))
            for _, e in incoming
        ]
        for (i, _), s in zip(incoming, scores):
            actions[i] += qty * s / sum(scores)

    def finish(self, actions: np.ndarray) -> np.ndarray:
        return np.clip(actions, self.env.action_space.low, self.env.action_space.high)

    def target_for(self, node: int, t: int) -> tuple[float, float]:  # (trigger s, order-up-to S)
        raise NotImplementedError

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        actions = np.zeros(len(self.env.network.reorder_links))
        if t >= self.env.num_periods:
            return actions
        for node in self.main_nodes:
            position, incoming = self.inventory_position(node, t)
            s, S = self.target_for(node, t)
            # Tolerance: position and s can tie to ~1e-14, and the strict comparison then flips
            # between platforms (seen on seeds 456 and 4044: Linux vs macOS arm64).
            if position < s - 1e-9:
                self.place(max(0.0, S - position), incoming, actions)
        return self.finish(actions)


class BaseStockPolicy(_OrderUpToBase):
    """Newsvendor / base-stock: order up to S every period (trigger s = S)."""

    name = "base_stock"

    def __init__(self, env, *, blind: bool = True):
        super().__init__(env, blind=blind)
        self.cr = {}
        for node in self.main_nodes:
            g = self.env.graph
            h = g.nodes[node].get("h", 0.1)
            if node in self.env.network.retail:
                # Retailer's stock-out cost is the backlog penalty on its customer edge.
                b = max((g.edges[(node, k)].get("b", 0) for k in g.successors(node)), default=0)
            else:
                # Upstream nodes: a stock-out forfeits the margin (sell price - buy price).
                sell = max((g.edges[(node, k)].get("p", 0.0) for k in g.successors(node)), default=0.0)
                buy = min(
                    (g.edges[e].get("p", 0.0) for e in self.env.network.reorder_links if e[1] == node), default=0.0
                )
                b = max(sell - buy, 0.5)
            self.cr[node] = b / (b + h) if (b + h) > 0 else 0.5

    def target_for(self, node, t):
        mu_L, sigma_L = self.lead_time_demand(t, self.max_L[node])
        S = max(0.0, mu_L + norm.ppf(self.cr[node]) * sigma_L) if mu_L > 0 else 0.0
        return S, S  # trigger equals target: order the gap every period


class SSPolicy(_OrderUpToBase):
    """(s,S): reorder point s = mean lead-time demand + z*std; order up to S = s + EOQ."""

    name = "sS"

    def __init__(self, env, *, blind: bool = True, service_level: float = 0.95):
        super().__init__(env, blind=blind)
        self.z = norm.ppf(service_level)
        self.h, self.K = {}, {}
        g = self.env.graph
        for node in self.main_nodes:
            self.h[node] = g.nodes[node].get("h", 0.1)
            incoming = [e for e in self.env.network.reorder_links if e[1] == node]
            K = float(np.mean([g.edges[e].get("K", 0.0) for e in incoming])) if incoming else 0.0
            if K == 0.0:
                # Serial-v0 has no fixed ordering cost, so (s,S) would collapse to
                # base-stock.  The paper keeps batching alive with a small virtual cost.
                K = g.nodes[node].get("o", 0.01) * 10 if node in self.env.network.factory else self.h[node] * 10
            self.K[node] = K

    def target_for(self, node, t):
        mu_L, sigma_L = self.lead_time_demand(t, self.max_L[node])
        mu, _ = self.demand_stats(t)
        s = mu_L + self.z * sigma_L
        eoq = np.sqrt(2 * mu * self.K[node] / self.h[node]) if (self.h[node] > 0 and mu > 0) else mu_L
        return s, s + eoq
