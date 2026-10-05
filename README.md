# inventory-rl-shift

**Robustness of replenishment policies to demand shift: classical, reinforcement-learning
and hybrid policies under a controlled protocol.**
Policies are trained on stationary demand only, then scored on identical demand paths
against a perfect-information oracle across six demand regimes.

Course project for MECE 689 (Reinforcement Learning, RIT, Fall 2026). Author: Karthik Mattu.

## The problem in one paragraph

A retailer, a distributor and a factory each decide every day how much to order from the stage above them.
Orders take four days to arrive. Customers show up with random demand; unserved customers wait (and cost a
penalty), unsold stock costs a holding fee. The goal is profit over a 30-day episode. Textbook rules
(base-stock, (s,S)) handle this well **when demand behaves the way the rule assumes**. Real demand drifts,
swings with the season, jumps after a promotion, or has fat tails. This project trains policies on
well-behaved demand only and then measures, with confidence intervals, how each kind of policy degrades
when demand is not what it was trained on.

## What makes the measurement fair

* **Same customers for everyone.** A seed fixes the demand path; every policy is scored on identical paths.
* **Score = % of oracle.** The oracle solves a linear programme with full knowledge of future demand; its
  profit is the ceiling for that path. 100% means "could not have done better".
* **Many seeds, intervals, not single numbers.** Ten evaluation seeds (the benchmark paper's own) and,
  for RL, five independent training runs.

## Environment

[`gym-invmgmt`](https://github.com/r2barati/gym-invmgmt) `Serial-v0` (Barati & Hu, 2026, arXiv:2605.11355),
a Gymnasium environment:

| Piece | Serial-v0 |
|---|---|
| Observation (15 numbers) | last demand, backlog, stock at 3 nodes, units arriving in the next 4 days at 2 nodes, period index, sentiment (constant) |
| Action (3 numbers) | order quantity on each of the 3 supply links, continuous, ≥ 0 |
| Reward | that day's profit = sales revenue − purchase cost − holding − in-transit holding − backlog penalty |
| Episode | 30 days (100 in the `long_horizon` regime) |
| Demand | Poisson, mean 20/day, in the base regime |

### Demand regimes (`src/invshift/envs.py`)

| Regime | What changes | Why it is in the grid |
|---|---|---|
| `stationary` | nothing (train regime, control) | in-distribution reference |
| `trend` | mean grows 5%/day (20 → 49) | slow drift |
| `seasonal` | ±50% sine wave over 30 days | predictable cycle |
| `shock` | mean doubles permanently on day 15 | sudden break |
| `heavy_tailed` | same mean, 5× Poisson variance (negative binomial) | fat tails (paper's §5.3 ask) |
| `long_horizon` | 100-day episode | horizon drift (paper's §5.3 ask) |

![regimes](results/stage0_demand_regimes.png)

## Stage 0 results (classical baselines, 10 seeds)

Our own implementations of the two textbook rules reproduce the benchmark paper's published numbers for
the stationary scenario **to the cent** (oracle 1023.94, base-stock 776.86, (s,S) 872.94; see
`tests/test_stage0.py`). Across regimes, % of oracle (mean over 10 seeds):

| policy | stationary | trend | seasonal | shock | heavy_tailed | long_horizon |
|---|---|---|---|---|---|---|
| base-stock (blind) | 75.9 | 31.9 | 82.4 | 39.2 | 80.2 | 13.9 |
| base-stock (informed) | 81.4 | 44.6 | 90.3 | 44.9 | 75.3 | 21.2 |
| (s,S) (blind) | **85.3** | **52.0** | 83.2 | **51.0** | **81.4** | **92.7** |
| (s,S) (informed) | 84.6 | 63.1 | 87.3 | 63.6 | 83.8 | 91.6 |

![baselines](results/stage0_baselines.png)

Two things already visible: (1) the drift regimes (`trend`, `shock`) cut every classical rule roughly in
half, which is the gap RL has to close; (2) the benchmark paper's base-stock heuristic under-orders at the
factory and starves the chain over long horizons (13.9% at 100 days), while (s,S) does not. The hybrid
"RL on top of a rule" agent in later stages will therefore sit on (s,S), not on base-stock.

"Blind" = the rule only sees past demand (fair comparison with RL). "Informed" = the rule is told the true
future mean (a diagnostic, not a realistic policy). Random ordering scores −2,900% and is omitted from the plot.

## Plan

| Stage | What gets built | Status |
|---|---|---|
| 0 | Environment, regimes, classical baselines, oracle, evaluation harness, tests | **done** |
| 1 | PPO and SAC trained on `stationary`, learning curves, small hyper-parameter sweep | next |
| 2 | Full regime × seed evaluation with bootstrap confidence intervals | |
| 3 | Residual RL on top of (s,S); history-conditioned observation | |
| 4 | Ablations: domain randomisation on/off, residual vs raw, history on/off, backlog vs lost sales | |
| 5 | Failure analysis across the shift boundary, paper, slides | |

## Setup

```bash
git clone <this repo> && cd inventory-rl-shift
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pytest -q                        # ~3 s: env runs, demand reproducible, baselines match the paper
python scripts/run_baselines.py  # ~2 min on CPU: regenerates results/stage0_*
```

## Repository layout

```
configs/experiment.yaml      regimes, seeds, scoring — edit here, not in code
src/invshift/envs.py         regime catalogue + make_env()
src/invshift/policies/       base.py (interface), classical.py (base-stock, (s,S)), oracle.py (LP ceiling)
src/invshift/evaluate.py     run policies × regimes × seeds → tidy DataFrame with % of oracle
scripts/run_baselines.py     Stage 0 table and figures
tests/                       pytest suite (includes the to-the-cent check against the paper)
results/                     CSVs and figures committed for the proposal
docs/                        notes (learning notes, decisions)
```

## Literature the question comes from

* Barati & Hu (2026), *gym-invmgmt*, §5.2–5.3: calls for multi-seed training with confidence intervals and
  for stress tests with heavy-tailed demand and 100–365 period horizons. arXiv:2605.11355
* Gijsbrechts et al. (2022), M&SOM, §8: "before applying DRL in practice, we recommend to study performance
  in non-stationary environments … with unknown demands that must be learned from historical data."
* Maggiar et al. (2025, Amazon), §5.1: training data "subject to drift over time". arXiv:2507.22040
* Stranieri et al. (2025): inventory problems "lack a single policy class that delivers universally
  acceptable performance". arXiv:2501.10895

## Attribution

The oracle LP in `src/invshift/policies/oracle.py` is vendored from the paper repository
[r2barati/gym-invmgmt-paper](https://github.com/r2barati/gym-invmgmt-paper) (MIT, © 2026 Reza Barati).
The classical rules are re-implemented here with the same logic so results are comparable.
