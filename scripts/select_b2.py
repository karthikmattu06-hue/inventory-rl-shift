"""Option B2: apply the pre-registered selection rule and write the final-run configs.

Usage (repo root, after both B2 tuning sweeps have finished)::

    python scripts/select_b2.py

The rule (claude/design-review-b2-tuning-2026-11-12.md, fixed before any B2 run):

* Score of a candidate = mean over the 3 tuning seeds of the VALIDATION PROFIT
  RATIO (total profit / total oracle profit over the 100 data/m5_val2.csv
  windows), read from each run's learning curve at the candidate's training
  length.  One tuning run covers both lengths:
      PPO family: 1M and 3M steps;   SAC: 150k and 300k steps.
* For each family (PPO, PPO + history, hybrid, SAC) and each cost structure,
  the highest score wins.  A candidate within 0.05 points of the best counts
  as a tie, and a tie goes to the candidate listed first: configurations in
  grid order (configs/b2_tune_*.yaml, Stage 1 settings first), and within a
  configuration the shorter training length first.
* Nothing is chosen after this script.  The test set is not read.

Writes:
  results/m5train_b2/selection.csv          every candidate's score, winners marked
  configs/b2_final_ppo.yaml, b2_final_sac.yaml   winners, 5 seeds (0-4), selected length
  configs/b2_models.yaml, b2_models_ls.yaml      policy name -> folder, for run_m5future.py --b2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = {"ppo": (1_000_000, 3_000_000), "sac": (150_000, 300_000)}
TIE = 0.05
# Family of a tuning tag, and the policy name it becomes in the B2 test (scripts/run_m5future.py).
FAMILIES = {"b2_ppo_": "ppo_m5", "b2_hist5_": "ppo_hist5_m5", "b2_hybrid_": "hybrid_m5", "b2_sac_": "sac_m5"}
# Option-B run of the same family ("<name>_B" rows show what tuning bought) and synthetic-trained twins.
B_RUNS = {"": {"ppo_m5_B": "runs/ppo/ppo_m5", "sac_m5_B": "runs/sac/sac_m5", "hybrid_m5_B": "runs/ppo/residual5_m5",
               "ppo_hist5_m5_B": "runs/ppo/hist5_m5"},
          "_ls": {"ppo_m5_B": "runs/ppo/ppo_m5_ls", "sac_m5_B": "runs/sac/sac_m5_ls",
                  "hybrid_m5_B": "runs/ppo/residual5_m5_ls", "ppo_hist5_m5_B": "runs/ppo/hist5_m5_ls"}}
SYNTHETIC = {"": {"ppo": "runs/ppo/ppo_t60", "sac": "runs/sac/sac_t60", "residual5": "runs/ppo/residual5_t60",
                  "ppo_hist5": "runs/ppo/hist5_t60"},
             "_ls": {"ppo": "runs/ppo/ppo_t60_ls", "sac": "runs/sac/sac_t60_ls", "residual5": "runs/ppo/residual5_t60_ls",
                     "ppo_hist5_dr": "runs/ppo/ppo_hist5_dr_t60_ls"}}


def curve_value(curve: pd.DataFrame, length: int, eval_every: int) -> float:
    """profit_ratio at the evaluation point nearest ``length`` (must be within half an evaluation interval)."""
    i = (curve.timesteps - length).abs().idxmin()
    if abs(curve.timesteps[i] - length) > eval_every / 2:
        raise ValueError(f"no learning-curve point near {length} steps (nearest {curve.timesteps[i]})")
    return float(curve.profit_ratio[i])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--tune-configs", default=str(ROOT / "configs"), help="folder with b2_tune_{ppo,sac}.yaml (testing)")
    ap.add_argument("--lengths", default=None, help='testing only, e.g. "ppo=2048,4096;sac=1024,2048"')
    args = ap.parse_args()
    if args.lengths:
        for part in args.lengths.split(";"):
            algo, vals = part.split("=")
            LENGTHS[algo] = tuple(int(v) for v in vals.split(","))

    rows, order = [], 0
    sweeps = {algo: yaml.safe_load((Path(args.tune_configs) / f"b2_tune_{algo}.yaml").read_text()) for algo in ("ppo", "sac")}
    for algo, sw in sweeps.items():
        for tag, ov in sw["grid"].items():
            fam = next(name for prefix, name in FAMILIES.items() if tag.startswith(prefix))
            cost = "lostsales" if tag.endswith("_ls") else "backlog"
            curves = []
            for seed in sw["seeds"]:
                path = Path(args.runs) / algo / tag / f"seed{seed}" / "learning_curve.csv"
                if not (path.parent / "run.json").exists():
                    raise FileNotFoundError(f"tuning run not finished: {path.parent} (finish the sweep first)")
                curves.append(pd.read_csv(path))
            for length in LENGTHS[algo]:
                vals = [curve_value(c, length, ov["eval_every"]) for c in curves]
                rows.append({"order": order, "algo": algo, "family": fam, "cost": cost, "tag": tag, "timesteps": length,
                             "score": sum(vals) / len(vals), "per_seed": " ".join(f"{v:.2f}" for v in vals),
                             "overrides": ov})
                order += 1
    df = pd.DataFrame(rows)
    df["selected"] = False
    for (fam, cost), sub in df.groupby(["family", "cost"]):
        near = sub[sub.score >= sub.score.max() - TIE]
        df.loc[near.index[near.order.argmin()], "selected"] = True  # first listed among the near-best

    out = ROOT / "results" / "m5train_b2"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns="overrides").to_csv(out / "selection.csv", index=False)

    finals = {"ppo": {}, "sac": {}}
    models = {"": {}, "_ls": {}}
    for r in df[df.selected].itertuples():
        sfx = "_ls" if r.cost == "lostsales" else ""
        final_tag = f"{r.family.removesuffix('_m5')}_b2final{sfx}"
        finals[r.algo][final_tag] = {**r.overrides, "timesteps": int(r.timesteps)}
        models[sfx][r.family] = f"runs/{r.algo}/{final_tag}"
        print(f"[{r.cost:9s}] {r.family:13s} <- {r.tag} at {r.timesteps:,} steps: validation profit ratio {r.score:.2f} "
              f"(seeds {r.per_seed})")
    for algo, grid in finals.items():
        (ROOT / "configs" / f"b2_final_{algo}.yaml").write_text(
            "# Option B2 final runs: the settings scripts/select_b2.py chose on the validation period.\n"
            "# Generated; do not edit by hand.  5 seeds at the selected training length.\n#\n"
            f"#   python scripts/sweep.py configs/b2_final_{algo}.yaml --jobs 2 --results results/m5train_b2/final\n\n"
            + yaml.safe_dump({"algo": algo, "timesteps": max(LENGTHS[algo]), "seeds": [0, 1, 2, 3, 4],
                              "last_k_steps": 100_000 if algo == "ppo" else 50_000, "grid": grid}, sort_keys=False))
    for sfx, m in models.items():
        name = f"b2_models{sfx}.yaml"
        (ROOT / "configs" / name).write_text(
            "# Option B2: policy name -> trained folder (scripts/run_m5future.py --b2 --models-file).  Generated.\n"
            + yaml.safe_dump({**m, **B_RUNS[sfx], **SYNTHETIC[sfx]}, sort_keys=False))
    print("wrote results/m5train_b2/selection.csv, configs/b2_final_{ppo,sac}.yaml, configs/b2_models{,_ls}.yaml")


if __name__ == "__main__":
    main()
