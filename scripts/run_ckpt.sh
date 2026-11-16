#!/usr/bin/env bash
# Best-checkpoint retrain and re-scoring (claude/design-review-best-checkpoint-2026-11-16.md).
#
# Usage (repo root, venv active):   bash scripts/run_ckpt.sh
#
# 1. Retrains the 11 collapsed configurations into runs/*/*_ckpt (same settings and seeds;
#    train.py now also keeps the best-validation checkpoint).  Resumable: finished runs are skipped.
# 2. Re-scores them with the best checkpoint (":best" in configs/*ckpt*.yaml):
#      synthetic regimes (run_grid)            -> results/ckpt/synthetic_{backlog,lostsales}
#      M5-future, 50 and 200 windows, B and B2 -> results/ckpt/m5train*/...
# 3. Combines the M5 test sets                 -> results/ckpt/m5_test_extension.csv
# Nothing under results/ outside results/ckpt is touched.
set -euo pipefail
export PYTHONUNBUFFERED=1
J=${JOBS:-4}
R=results/ckpt
mkdir -p $R

python scripts/sweep.py configs/ckpt_ppo.yaml --jobs "$J" --results $R/training
python scripts/sweep.py configs/ckpt_sac.yaml --jobs "$J" --results $R/training

python scripts/run_grid.py --eval-periods 60 --models-file configs/ckpt_models.yaml --out $R/synthetic_backlog
python scripts/run_grid.py --eval-periods 60 --exp-config configs/experiment_lostsales.yaml \
    --models-file configs/ckpt_models_ls.yaml --out $R/synthetic_lostsales

LS=configs/experiment_lostsales.yaml
for T in m5future m5future2; do
  S=$([ "$T" = m5future ] && echo "" || echo "_future2")
  python scripts/run_m5future.py --test-set $T --models-file configs/m5train_models_ckpt.yaml --out $R/m5train/backlog$S
  python scripts/run_m5future.py --test-set $T --exp-config $LS --models-file configs/m5train_models_ckpt_ls.yaml --out $R/m5train/lostsales$S
  python scripts/run_m5future.py --test-set $T --b2 --models-file configs/b2_models_ckpt.yaml --out $R/m5train_b2/backlog$S
  python scripts/run_m5future.py --test-set $T --b2 --exp-config $LS --models-file configs/b2_models_ckpt_ls.yaml --out $R/m5train_b2/lostsales$S
done
python scripts/combine_m5_tests.py --results-root $R
echo "best-checkpoint retrain and re-scoring done -> $R"
