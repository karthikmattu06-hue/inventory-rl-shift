# Learning notes — Stage 1: PPO and SAC on stationary demand

Plain-language record of what Stage 1 did, why, and what it showed. It feeds the
methodology and results sections of the paper. Numbers are % of the oracle's
profit on the 10 tuning seeds (100–109) unless stated otherwise.

## 1. What changed in the environment for RL, and why

| Change | What it does | Why |
|---|---|---|
| Action rescaling | The network outputs three numbers in [-1, 1]; we map them to orders of 0–100 units per link. | The raw action range is 0–3200 units. A fresh network outputs values near zero, which would mean almost no orders and endless stock-outs. 100 is above the largest order the oracle ever places (90, seasonal regime) and equals the factory's capacity. |
| Observation trimming | We remove the period index *t* and a column that is always 1.0, leaving 13 numbers. | Episodes end by time-out, so the learner is trained as if the supply chain keeps running. Under that view *t* carries no information, and in the 100-period test regime it would take values never seen in training. The classical rules do not know the horizon either, so the comparison stays fair. |
| Normalisation (SB3 `VecNormalize`) | Keeps a running mean and standard deviation of observations and rewards and feeds the network standardised values. | Stock levels (~100) and rewards (~30) are on awkward scales for a neural network; SAC is especially sensitive to this. The statistics are saved with the model and frozen at evaluation, so test regimes cannot update them. |
| Discount γ = 0.99 | Training weights future rewards slightly less than present ones. | Training with γ = 1 on 30–100 period episodes makes learning noisy (Prof. Baheri's Phase 1 feedback). The score we report is still the undiscounted total profit. |

## 2. Algorithms, in one sentence each

- **PPO (Proximal Policy Optimization):** collects a batch of experience with the current policy, then improves the policy on that batch while a clipping rule stops any single update from moving it too far.
- **SAC (Soft Actor-Critic):** stores every transition in a replay buffer and learns from it repeatedly; it is rewarded for keeping its actions somewhat random (high entropy), which keeps it exploring, and tunes how random to be on its own.

## 3. Hyper-parameter sweeps

Rules, fixed before seeing results: one setting changed at a time from the default; the same number of configurations for both algorithms (8 configurations × 3 seeds); ranking by the mean over the last part of each run, because any single learning-curve point varies by about ±2 points; tuning seeds kept separate from the 10 reporting seeds and the 5 training seeds.

**PPO** (300k steps per run). The top four configurations (default, entropy bonus 0.01, larger network, shorter rollouts) are within 0.4 points of each other, about the same as the variation between seeds. The whole sweep spans 2.4 points. The two lowest (rollout length 2048, learning rate 1e-4) learn more slowly per step and may simply not have finished within 300k steps. **Carried forward: default.**

**SAC** (150k steps per run). The sweep spans about 10 points, so SAC is far more sensitive to its settings than PPO. The best two were one gradient update per transition (`utd_1`, 85.7) and learning rate 1e-3 (85.6). We chose `utd_1` because its curves rose smoothly on every seed with the smallest spread in the sweep (0.07), while learning rate 1e-3 dropped to −269% at 40k steps before recovering. With γ = 0.995, one seed collapsed temporarily to −20%. **Carried forward: `utd_1`.**

Both sweeps found γ = 0.995 worse than 0.99, which supports the feedback.

## 4. Final runs (5 training seeds each)

| | Steps | Plateau (mean of last 100k steps) | Spread over seeds (std) |
|---|---|---|---|
| PPO, default | 1M | 85.3% | 0.84 |
| SAC, `utd_1` | 300k | 85.7% | 0.11 |
| (s,S) rule, same seeds | — | 84.9% | — |
| Order 20 every period | — | 71.6% | — |

Figure: `results/stage1_learning_curves.pdf`. Tables: `results/stage1_sweeps.tex`.

## 5. What this shows

1. **Both algorithms learn a useful policy.** Each clears the "order 20" floor by about 14 points and matches the (s,S) rule. The gym-invmgmt paper reported negative profit for SAC on this setting; with action rescaling and normalisation SAC is competitive here. We did not reproduce their configuration, so we cannot say which difference explains the gap.
2. **PPO, SAC and (s,S) all stop at about 85–86% of the oracle.** Three very different methods reaching the same level suggests most of the remaining gap is the cost of not knowing future demand, which the oracle does. Stationary demand therefore does not separate the policies; the demand-shift regimes in Stage 2 are where differences can appear.
3. **The 0.4-point difference between SAC and PPO is not meaningful yet.** It is smaller than PPO's seed spread. Stage 2's confidence intervals will decide whether any difference holds.
4. **SAC needs fewer samples; PPO needs less computer time.** At 20k steps SAC is at 80% and PPO at 51%. But one SAC run of 300k steps costs about 12 minutes alone on the Mac, against under 2 minutes for 1M PPO steps.
5. **SAC is more sensitive to settings but more consistent across seeds once tuned.** Its sweep spread was four times PPO's; its final seed spread was eight times smaller.

## 6. Practical notes

- Running five SAC jobs in parallel took 44 minutes on the Mac, roughly the same as running them one after another; the laptop does not have enough fast cores for five at once. Two at a time is the sensible limit.
- pulp 4.x removed `LpVariable.dicts`, which the oracle uses; pyproject pins `pulp<4`.

## 7. Reading used in this stage

- OpenAI Spinning Up, PPO and SAC pages (Background sections): https://spinningup.openai.com/en/latest/algorithms/ppo.html, https://spinningup.openai.com/en/latest/algorithms/sac.html
- Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- Stable-Baselines3 documentation, vectorised environments and `VecNormalize`: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
