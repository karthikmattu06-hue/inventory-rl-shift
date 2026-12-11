# inventory-rl-shift

**Does reinforcement learning make inventory ordering robust to demand shifts?**

Course project for MECE 689 (Reinforcement Learning, RIT, Fall 2026). Author: Karthik Mattu.

Most reinforcement-learning (RL) studies of inventory ordering train and test a policy on the same
kind of demand. This project trains policies on steady demand and then tests them when demand
shifts, against the classical (s,S) ordering rule. Policies trained on steady demand match the
rule until the average demand moves, and then fall well behind. A tuned classical rule stays the
safer choice in this setting.

## The setup in one paragraph

A factory, a distributor and a retailer each decide every period how much to order from the stage
above. Shipments take four periods. Customers arrive with random demand that averages 20 units.
Unserved customers wait and cost a penalty, and unsold stock costs a holding fee. An episode lasts
60 periods. The simulator is `Serial-v0` from
[`gym-invmgmt`](https://github.com/r2barati/gym-invmgmt) (Barati & Hu, 2026).

Every policy is scored on the same demand paths. The score is **profit as a percentage of an
oracle's profit**, where the oracle knows all future demand and solves a linear programme. 100
means "could not have done better".

## What is compared

| Policy | What it is |
|---|---|
| (s,S) rule | Classical rule. Reorder when stock falls below `s`, up to `S`. Sees the last five demands. |
| (s,S)+k | The rule plus `k` extra units on every order. No learning. Shows what extra stock alone buys. |
| PPO, SAC | Two RL algorithms (Stable-Baselines3), trained on steady demand. |
| Hybrid | PPO corrects each (s,S) order by at most 5 units. |
| PPO with history | PPO that also sees the last five demands. |
| Randomised training | The same policies trained on demand with random trends, swings and jumps at half the test strength. |
| Oracle, random ordering | The ceiling and the floor of the score. |

Test conditions: steady, seasonal, heavy-tailed, long horizon, trend up, shock ×2, decline,
drop ×0.5 (`src/invshift/envs.py`), plus real Walmart sales from the M5 dataset replayed through
the same simulator.

## Main results

Scores are % of oracle profit, 60-period episodes, unmet demand waits (backlog).

| Policy | Steady | Trend up | Shock ×2 | Decline | Drop ×0.5 |
|---|---|---|---|---|---|
| (s,S) rule | 90.1 | 30.2 | 54.2 | 88.9 | 87.6 |
| (s,S) + 10 extra units | 86.8 | 48.6 | 72.7 | 73.8 | 69.6 |
| PPO, steady training | 90.5 | −18.4 | 7.5 | 82.0 | 81.0 |
| SAC, steady training | 91.4 | −7.6 | 17.6 | 76.3 | 75.8 |
| Hybrid, steady training | 89.9 | 29.1 | 53.4 | 85.2 | 85.1 |
| PPO with history, randomised training | 86.3 | 62.4 | 80.6 | 77.9 | 66.7 |

* RL trained on steady demand matches the rule while the average demand stays near 20 and falls
  up to 49 points behind when it moves away.
* Randomised training beats a rule holding the same extra stock when demand rises (+14 on trend,
  +8 on shock) and gives no gain when demand falls.
* On real Walmart sales, with RL and the rule tuned the same way on a validation period, PPO ties
  the rule (+1.0), the hybrid loses (−2.7) and SAC loses (−14.5). When unmet demand is lost
  instead of waiting, every RL policy loses.

![steady-trained policies](results/paper/fig_steady_trained.png)
![randomised training](results/paper/fig_randomised.png)

## Reproduce

Python 3.11. Everything runs on a laptop CPU.

```bash
git clone https://github.com/karthikmattu06-hue/inventory-rl-shift.git
cd inventory-rl-shift
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
```

**1. Check the installation (seconds).**

```bash
pytest -q
```

The tests include a check that our (s,S) rule and oracle reproduce the benchmark paper's
published numbers.

**2. Redraw the paper's figures from the saved results (under a minute).**

```bash
python scripts/plot_paper_figures.py     # writes results/paper/fig_*.png
```

This needs no trained models. It reads the score files in `results/` and the learning-curve
copies in `results/learning_curves/`.

**3. Re-run the classical rules and the random floor (minutes).**

```bash
python scripts/run_baselines.py
python scripts/random_floor.py
```

**4. Retrain and re-score everything (many hours).** Trained models are not stored in the repo.
Each config file's header gives its exact command. The main steps are

```bash
# synthetic demand: train, then score every policy in every condition
python scripts/sweep.py configs/final60_ppo.yaml --jobs 2 --results results/final60_training
python scripts/sweep.py configs/final60_sac.yaml --jobs 2 --results results/final60_training
python scripts/run_grid.py --eval-periods 60 --models-file configs/final60_models.yaml
python scripts/report_stage2.py          # tables and paired confidence intervals

# best-checkpoint retrain of the runs that collapsed, and their re-scoring
bash scripts/run_ckpt.sh

# real Walmart demand: tune on the validation period, retrain the winners, score on the test windows
python scripts/sweep.py configs/b2_tune_ppo.yaml --jobs 2 --results results/m5train_b2/tuning
python scripts/sweep.py configs/b2_tune_sac.yaml --jobs 2 --results results/m5train_b2/tuning
python scripts/tune_heuristics_m5.py --b2
python scripts/select_b2.py
python scripts/sweep.py configs/b2_final_ppo.yaml --jobs 2 --results results/m5train_b2/final
python scripts/sweep.py configs/b2_final_sac.yaml --jobs 2 --results results/m5train_b2/final
python scripts/run_m5future.py --b2
```

Training seeds are 0 to 4 and evaluation seeds are fixed in `configs/experiment.yaml`, so reruns
give the same numbers on the same machine.

**Data.** The processed Walmart windows used in the paper are in `data/` (`m5_pool2.csv` for
training, `m5_val2.csv` for validation, `m5_future.csv` and `m5_future2.csv` for testing). To
rebuild them, download `sales_train_evaluation.csv` from the
[M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) into `data/m5/` and
run `scripts/build_m5_windows.py` and `scripts/build_m5_pool.py`.

## Repository layout

```
configs/                     every experiment as a YAML file (seeds, conditions, training settings)
src/invshift/envs.py         demand conditions and make_env()
src/invshift/wrappers.py     observation, action scaling, hybrid orders, randomised training
src/invshift/policies/       classical rules, (s,S)+k control, oracle, RL policy loader
src/invshift/evaluate.py     policies × conditions × seeds → scores as % of oracle
src/invshift/stats.py        bootstrap confidence intervals and paired comparisons
scripts/                     training, sweeps, scoring, reports and figures
tests/                       pytest suite
results/                     score files, tables and figures (results/paper/ holds the paper's figures)
data/                        processed M5 windows
```

`results/protocol30/` holds the earlier results on 30-period episodes. The paper uses the
60-period results in `results/`.

## Use of AI tools

The author used Claude (Anthropic), a generative AI assistant, throughout this project. It was used
to write and debug the experiment code, to run the analysis and draw the figures, and to draft and
edit the text of the paper. The author chose the research question and the experimental design,
made the decisions at each stage, reviewed the code, the results and every section of the text,
and is responsible for the content.

## Attribution

The oracle in `src/invshift/policies/oracle.py` is taken from
[r2barati/gym-invmgmt-paper](https://github.com/r2barati/gym-invmgmt-paper) (MIT, © 2026 Reza Barati).
The classical rules are re-implemented here with the same logic so results are comparable.
Real demand comes from the M5 dataset (Makridakis et al., 2022).
