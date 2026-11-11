"""Stage 2 grid: every policy x every demand regime x every evaluation seed.

Usage (repo root, venv active)::

    python scripts/run_grid.py                                     # PPO + SAC finals, all regimes
    python scripts/run_grid.py --models ppo=runs/ppo/final sac=runs/sac/final residual=runs/residual/final

    # normaliser ablation: fixed-scale PPO, and the existing models evaluated without clipping
    python scripts/run_grid.py --models ppo=runs/ppo/final sac=runs/sac/final \
        ppo_fixed=runs/ppo/fixedscale ppo_noclip=runs/ppo/final:noclip sac_noclip=runs/sac/final:noclip

What it does
------------
* RL policies: each ``name=folder`` points at a folder of ``seed*/`` runs from
  ``scripts/train.py``.  Every training seed becomes its own row set, labelled
  ``train_seed``, because training luck is one of the two sources of
  variation the statistics have to account for.
* Suffixes after the folder change how the same models are evaluated:
  ``:noclip`` removes the normaliser's clipping limit (``SB3Policy.from_run_dir``);
  ``:stochastic`` samples actions with the exploration noise the model trained with,
  instead of taking the average action (reproducible: the noise is seeded by the
  evaluation seed).  They can be combined, e.g. ``folder:noclip:stochastic``.
* Classical policies: base-stock and (s,S), each blind and informed, and the
  "order 20 every period" floor.  They have no training seed (``train_seed`` is
  empty), only demand-path luck.
* Every policy plays the same 10 demand paths per regime (the paper's seeds),
  so comparisons can be paired path by path.
* Regimes: the six test regimes from ``configs/experiment.yaml`` plus the
  paper's combined regime (trend + seasonal + shock), kept for the appendix
  cross-check against the benchmark's Table 4.

Baseline protocol (since Stage 6): ``--eval-periods 60 --models-file configs/final60_models.yaml``.
Without ``--eval-periods`` the benchmark's 30-period episodes are used; those results are kept
in results/protocol30/ as the benchmark-protocol comparison.

Outputs
-------
``results/stage2_scores.csv``   one row per (policy, train_seed, regime, eval_seed): profit,
                                % of oracle, fill rate, average inventory, backlog, order variability.
``results/stage3_deviation.csv``  hybrid policies only: per episode, how far the learned correction moved
                                the (s,S) orders (mean |correction| per link, share of periods at the bound)
``results/stage3_residual_trace.csv``  hybrid policies only: the (s,S) order and the correction, period by
                                period, on the trace seed
``results/stage2_traces.csv``   period-by-period record (demand, retail stock, backlog, the three
                                orders, profit) for one demand path per regime and every policy;
                                Stage 5's failure analysis reads this.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from invshift.envs import REGIMES, make_env
from invshift.evaluate import PAPER_SEEDS, evaluate, run_episode
from invshift.policies import BaseStockPolicy, ConstantPolicy, SSPolicy
from invshift.policies.control import OffsetSSPolicy
from invshift.policies.rl import load_rl_policy

ROOT = Path(__file__).resolve().parents[1]

# Display order used by every Stage 2 table.  "family" lets reports separate
# the fair comparison (blind rules) from the diagnostic (informed rules).
CLASSICAL = {
    "sS_blind": ("classical", lambda env, s: SSPolicy(env, blind=True)),
    "base_stock_blind": ("classical", lambda env, s: BaseStockPolicy(env, blind=True)),
    "order20": ("floor", lambda env, s: ConstantPolicy(env, 20.0)),
    "sS_informed": ("informed", lambda env, s: SSPolicy(env, blind=False)),
    "base_stock_informed": ("informed", lambda env, s: BaseStockPolicy(env, blind=False)),
}
# Stage 3 control: (s,S) + k extra units per link per period, no learning (policies/control.py).
# 10, 20 and 30 extend the line far enough left to compare with learned policies that give up
# a lot of profit on stationary demand.
for _k in (1, 2, 3, 4, 5, 10, 20, 30):
    CLASSICAL[f"sS_plus{_k}"] = ("control", lambda env, s, k=_k: OffsetSSPolicy(env, k))
APPENDIX_REGIMES = ["trend_seasonal_shock"]


def parse_models(items: list[str]) -> dict[str, tuple[Path, dict]]:
    """"name=folder[:noclip][:stochastic]" -> {name: (folder, load options)}."""
    out = {}
    for item in items:
        name, _, spec = item.partition("=")
        folder, *flags = spec.split(":")
        unknown = set(flags) - {"noclip", "stochastic"}
        if unknown:
            raise ValueError(f"unknown option(s) {unknown} in {item!r}")
        opts = {"clip_obs": float("inf") if "noclip" in flags else None, "stochastic": "stochastic" in flags}
        path = (ROOT / folder) if not Path(folder).is_absolute() else Path(folder)
        out[name] = (path, opts)
    return out


def rl_factories(models: dict[str, tuple[Path, dict]]) -> list[tuple[str, int, object]]:
    """(policy name, training seed, factory) for every saved run under each folder."""
    out = []
    for name, (folder, opts) in models.items():
        runs = sorted(folder.glob("seed*/run.json"))
        if not runs:
            raise FileNotFoundError(f"no finished runs (seed*/run.json) under {folder}")
        for run_json in runs:
            seed = int(run_json.parent.name.removeprefix("seed"))
            out.append((name, seed, load_rl_policy(run_json.parent, **opts)))
    return out


def deviation_for(name: str, train_seed: int, factory, regime: str, seed: int, backlog: bool, periods: int | None = None):
    """Play one episode with a hybrid policy and record (s,S)'s order and the correction each period."""
    env = make_env(regime, backlog=backlog, num_periods=periods)
    obs, _ = env.reset(seed=seed)
    pol = factory(env, seed)
    pol.reset(env)
    rows, done, t = [], False, 0
    while not done:
        order = pol.act(obs, t)
        rows.append({"t": t, **{f"base_link{k + 1}": b for k, b in enumerate(pol.last_base)},
                     **{f"residual_link{k + 1}": r for k, r in enumerate(pol.last_residual)}})
        obs, _, term, trunc, _ = env.step(order)
        done, t = term or trunc, t + 1
    per_period = pd.DataFrame(rows)
    res = per_period.filter(like="residual_link").to_numpy()
    summary = {
        "policy": name, "train_seed": train_seed, "regime": regime, "eval_seed": seed, "bound": pol.bound,
        "mean_abs_residual": float(np.abs(res).mean()),            # units per link per period
        "share_at_bound": float((np.abs(res) >= pol.bound - 1e-6).mean()),  # how often learning wanted more freedom
        "mean_residual": float(res.mean()),                         # + = orders more than (s,S), - = less
        "mean_base_order": float(per_period.filter(like="base_link").to_numpy().mean()),
    }
    per_period.insert(0, "policy", name)
    per_period.insert(1, "train_seed", train_seed)
    per_period.insert(2, "regime", regime)
    per_period.insert(3, "eval_seed", seed)
    return summary, per_period


def traces_for(policy_name: str, train_seed, factory, regime: str, seed: int, backlog: bool,
               periods: int | None = None) -> pd.DataFrame:
    env = make_env(regime, backlog=backlog, num_periods=periods)
    env.reset(seed=seed)
    tr = run_episode(env, factory(env, seed), seed, record=True)["trace"]
    T = len(tr["demand"])
    df = pd.DataFrame(
        {
            "policy": policy_name, "train_seed": train_seed, "regime": regime, "eval_seed": seed,
            "t": np.arange(T), "demand": tr["demand"], "retail_inventory": tr["retail_inventory"],
            "backlog": tr["backlog"], "profit": tr["profit"],
        }
    )
    orders = np.asarray(tr["orders"])
    for k in range(orders.shape[1]):
        df[f"order_link{k + 1}"] = orders[:, k]  # link 1 = retailer's order, 2 = distributor's, 3 = factory's
    return df


def periods_for(regime: str, eval_periods: int | None) -> int | None:
    """Episode length for one regime.  A regime that fixes its own length (long_horizon: 100)
    keeps it; every other regime uses --eval-periods, or the benchmark's 30 when that is not set."""
    return REGIMES[regime].get("num_periods") or eval_periods


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, metavar="NAME=FOLDER")
    ap.add_argument("--models-file", default=None, help="YAML file {name: folder[:option]} listing the RL models to score")
    ap.add_argument("--eval-periods", type=int, default=None,
                    help="episode length for scoring (default: the benchmark's 30). The study's baseline is 60.")
    ap.add_argument("--exp-config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--trace-seed", type=int, default=42, help="demand path whose per-period trace is saved")
    ap.add_argument("--no-appendix", action="store_true", help="skip the combined trend+seasonal+shock regime")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    if args.models_file:
        models = [f"{k}={v}" for k, v in yaml.safe_load(Path(args.models_file).read_text()).items()]
    else:
        models = args.models or ["ppo=runs/ppo/final", "sac=runs/sac/final"]

    exp = yaml.safe_load(Path(args.exp_config).read_text())
    # The combined trend+seasonal+shock regime exists only to cross-check the benchmark's 30-period
    # table; on longer episodes its demand passes the factory's capacity, so it is left out.
    appendix = [] if (args.no_appendix or args.eval_periods) else APPENDIX_REGIMES
    regimes = list(exp["test_regimes"]) + appendix
    seeds = [int(s) for s in exp.get("eval_seeds", PAPER_SEEDS)]
    backlog = bool(exp["backlog"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    P = {r: periods_for(r, args.eval_periods) for r in regimes}  # None = the benchmark's 30

    rl = rl_factories(parse_models(models))
    print(f"{len(rl)} RL runs + {len(CLASSICAL)} classical policies x {len(regimes)} regimes x {len(seeds)} seeds; "
          f"episode length {args.eval_periods or 30} (long_horizon: 100)")

    def score(policies: dict) -> pd.DataFrame:
        """evaluate() one regime at a time so each regime can have its own episode length."""
        parts = []
        for r in regimes:
            d = evaluate(policies, regimes=[r], seeds=seeds, backlog=backlog, num_periods=P[r], verbose=False)
            d["periods"] = P[r] or 30
            parts.append(d)
        return pd.concat(parts, ignore_index=True)

    t0 = time.perf_counter()
    frames = []
    df = score({k: f for k, (_, f) in CLASSICAL.items()})
    df["family"] = df["policy"].map({k: fam for k, (fam, _) in CLASSICAL.items()})
    df["train_seed"] = pd.NA
    frames.append(df)
    # RL runs: one pass per training seed so each row knows which run produced it.
    # The oracle's LP solutions are cached inside evaluate(), so they are solved once.
    for name, train_seed, factory in rl:
        df = score({name: factory})
        df["family"] = "rl"
        df["train_seed"] = train_seed
        frames.append(df)
        print(f"  {name} seed{train_seed}: done ({time.perf_counter() - t0:.0f}s)")

    scores = pd.concat(frames, ignore_index=True)
    lead = ["policy", "family", "train_seed", "regime", "periods", "seed"]
    scores = scores[lead + [c for c in scores.columns if c not in lead]].rename(columns={"seed": "eval_seed"})
    scores.to_csv(out / "stage2_scores.csv", index=False)

    traces = [traces_for(k, pd.NA, f, r, args.trace_seed, backlog, P[r]) for k, (_, f) in CLASSICAL.items() for r in regimes]
    traces += [traces_for(n, s, f, r, args.trace_seed, backlog, P[r]) for n, s, f in rl for r in regimes]
    pd.concat(traces, ignore_index=True).to_csv(out / "stage2_traces.csv", index=False)

    # Hybrid policies: how far did learning move the (s,S) orders?  (Prof. Baheri's point 4.)
    hybrids = [(n, s_, f) for n, s_, f in rl if getattr(f(None, 0), "bound", None)]
    if hybrids:
        summ, per = [], []
        for n, s_, f in hybrids:
            for r in regimes:
                for sd in seeds:
                    row, trace = deviation_for(n, s_, f, r, sd, backlog, P[r])
                    summ.append(row)
                    if sd == args.trace_seed:
                        per.append(trace)
        pd.DataFrame(summ).to_csv(out / "stage3_deviation.csv", index=False)
        pd.concat(per, ignore_index=True).to_csv(out / "stage3_residual_trace.csv", index=False)
        print(f"hybrid deviation: {len(summ)} episodes -> {out / 'stage3_deviation.csv'}")

    print(f"\n{len(scores)} episodes in {time.perf_counter() - t0:.0f}s -> {out / 'stage2_scores.csv'}")
    quick = scores.groupby(["policy", "regime"])["pct_of_oracle"].mean().unstack().reindex(columns=regimes).round(1)
    print("\nmean % of oracle (quick look; confidence intervals come from scripts/report_stage2.py):")
    print(quick.to_string())


if __name__ == "__main__":
    main()
