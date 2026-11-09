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

from invshift.envs import make_env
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
for _k in (1, 2, 3, 4, 5):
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


def deviation_for(name: str, train_seed: int, factory, regime: str, seed: int, backlog: bool):
    """Play one episode with a hybrid policy and record (s,S)'s order and the correction each period."""
    env = make_env(regime, backlog=backlog)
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


def traces_for(policy_name: str, train_seed, factory, regime: str, seed: int, backlog: bool) -> pd.DataFrame:
    env = make_env(regime, backlog=backlog)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["ppo=runs/ppo/final", "sac=runs/sac/final"], metavar="NAME=FOLDER")
    ap.add_argument("--exp-config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--trace-seed", type=int, default=42, help="demand path whose per-period trace is saved")
    ap.add_argument("--no-appendix", action="store_true", help="skip the combined trend+seasonal+shock regime")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    exp = yaml.safe_load(Path(args.exp_config).read_text())
    regimes = list(exp["test_regimes"]) + ([] if args.no_appendix else APPENDIX_REGIMES)
    seeds = [int(s) for s in exp.get("eval_seeds", PAPER_SEEDS)]
    backlog = bool(exp["backlog"])
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rl = rl_factories(parse_models(args.models))
    print(f"{len(rl)} RL runs + {len(CLASSICAL)} classical policies x {len(regimes)} regimes x {len(seeds)} seeds")

    t0 = time.perf_counter()
    frames = []
    # Classical rules: one evaluate() call covers all of them.
    df = evaluate({k: f for k, (_, f) in CLASSICAL.items()}, regimes=regimes, seeds=seeds, backlog=backlog, verbose=False)
    df["family"] = df["policy"].map({k: fam for k, (fam, _) in CLASSICAL.items()})
    df["train_seed"] = pd.NA
    frames.append(df)
    # RL runs: one call per training seed so each row knows which run produced it.
    # The oracle's LP solutions are cached inside evaluate(), so they are solved once.
    for name, train_seed, factory in rl:
        df = evaluate({name: factory}, regimes=regimes, seeds=seeds, backlog=backlog, verbose=False)
        df["family"] = "rl"
        df["train_seed"] = train_seed
        frames.append(df)
        print(f"  {name} seed{train_seed}: done ({time.perf_counter() - t0:.0f}s)")

    scores = pd.concat(frames, ignore_index=True)
    cols = ["policy", "family", "train_seed", "regime", "seed"] + [c for c in scores.columns if c not in
                                                                    {"policy", "family", "train_seed", "regime", "seed"}]
    scores = scores[cols].rename(columns={"seed": "eval_seed"})
    scores.to_csv(out / "stage2_scores.csv", index=False)

    traces = [traces_for(k, pd.NA, f, r, args.trace_seed, backlog) for k, (_, f) in CLASSICAL.items() for r in regimes]
    traces += [traces_for(n, s, f, r, args.trace_seed, backlog) for n, s, f in rl for r in regimes]
    pd.concat(traces, ignore_index=True).to_csv(out / "stage2_traces.csv", index=False)

    # Hybrid policies: how far did learning move the (s,S) orders?  (Prof. Baheri's point 4.)
    hybrids = [(n, s_, f) for n, s_, f in rl if getattr(f(None, 0), "bound", None)]
    if hybrids:
        summ, per = [], []
        for n, s_, f in hybrids:
            for r in regimes:
                for sd in seeds:
                    row, trace = deviation_for(n, s_, f, r, sd, backlog)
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
