"""Run a hyper-parameter sweep (a grid of train.py settings x seeds) and rank the results.

Usage (repo root, venv active)::

    python scripts/sweep.py configs/sweep_ppo.yaml            # run everything, then rank
    python scripts/sweep.py configs/sweep_ppo.yaml --jobs 2   # two training runs at a time
    python scripts/sweep.py configs/sweep_ppo.yaml --collect-only   # just rebuild the table

How it works
------------
* Each (configuration, seed) pair becomes one call to ``scripts/train.py`` with
  ``--tag <configuration>`` and the configuration's ``--set`` overrides, so the
  outputs land in ``runs/<algo>/<configuration>/seed<k>/`` exactly like a
  hand-started run.
* A pair whose ``run.json`` already exists is skipped, so a killed sweep can be
  restarted and picks up where it stopped.
* Ranking: for every run, average the learning curve's % of oracle over the
  last ``last_k_steps`` steps (the final point alone is too noisy), then
  average that over seeds.  The table is written to
  ``results/<algo>_sweep.csv`` and printed, best first.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def overrides_to_args(overrides: dict) -> list[str]:
    """{"ppo.learning_rate": 1e-4, "ppo.policy_kwargs.net_arch": [256, 256]} -> ["--set", "ppo.learning_rate=0.0001", ...]

    Values are written back as YAML so train.py's ``yaml.safe_load`` reads them
    with the right type (list stays list, float stays float).
    """
    args = []
    for key, value in overrides.items():
        if key == "timesteps":  # per-configuration training length (option B2 final runs); not a train.py setting
            continue
        args += ["--set", f"{key}={yaml.safe_dump(value, default_flow_style=True).strip()}"]
    return args


def run_one(algo: str, tag: str, seed: int, timesteps: int, overrides: dict, out: Path) -> tuple[str, int, bool]:
    run_dir = out / algo / tag / f"seed{seed}"
    if (run_dir / "run.json").exists():
        return tag, seed, True  # already done
    cmd = [
        sys.executable, str(ROOT / "scripts" / "train.py"),
        "--algo", algo, "--seed", str(seed), "--timesteps", str(timesteps),
        "--tag", tag, "--out", str(out), "--quiet", *overrides_to_args(overrides),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED {tag} seed{seed}:\n{res.stderr[-2000:]}", file=sys.stderr)
        return tag, seed, False
    print(res.stdout.strip().splitlines()[-1])  # train.py's "done: ..." line
    return tag, seed, True


def collect(sweep: dict, out: Path) -> pd.DataFrame:
    """One row per configuration: mean and std over seeds of the last-k-steps average."""
    algo, total, last_k = sweep["algo"], sweep["timesteps"], sweep["last_k_steps"]
    rows = []
    for tag, overrides in sweep["grid"].items():
        total = overrides.get("timesteps", sweep["timesteps"])
        per_seed = []
        for seed in sweep["seeds"]:
            run_dir = out / algo / tag / f"seed{seed}"
            curve_path = run_dir / "learning_curve.csv"
            if not curve_path.exists():
                continue
            curve = pd.read_csv(curve_path)
            tail = curve[curve["timesteps"] >= total - last_k]
            per_seed.append(tail["pct_of_oracle_mean"].mean())
        if not per_seed:
            continue
        s = pd.Series(per_seed)
        rows.append(
            {
                "config": tag,
                "overrides": json.dumps(overrides),
                "n_seeds": len(per_seed),
                "pct_of_oracle_lastk_mean": round(s.mean(), 2),
                "pct_of_oracle_lastk_std": round(s.std(ddof=0), 2),
                "per_seed": " ".join(f"{v:.1f}" for v in per_seed),
            }
        )
    df = pd.DataFrame(rows).sort_values("pct_of_oracle_lastk_mean", ascending=False).reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_config")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--jobs", type=int, default=1, help="training runs in parallel (each uses n_envs processes' worth of CPU)")
    ap.add_argument("--collect-only", action="store_true", help="skip training; rebuild the table from existing runs")
    args = ap.parse_args()

    sweep = yaml.safe_load(Path(args.sweep_config).read_text())
    out = Path(args.out)

    if not args.collect_only:
        jobs = [
            (sweep["algo"], tag, seed, overrides.get("timesteps", sweep["timesteps"]), overrides, out)
            for tag, overrides in sweep["grid"].items()
            for seed in sweep["seeds"]
        ]
        print(f"{len(jobs)} runs ({len(sweep['grid'])} configs x {len(sweep['seeds'])} seeds), {args.jobs} at a time")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda j: run_one(*j), jobs))

    df = collect(sweep, out)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"{sweep['algo']}_sweep.csv"
    df.to_csv(path, index=False)
    print(f"\nranked by mean % of oracle over the last {sweep['last_k_steps']} steps (saved to {path}):\n")
    print(df.drop(columns="overrides").to_string(index=False))


if __name__ == "__main__":
    main()
