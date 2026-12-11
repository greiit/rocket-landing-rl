# Tabular hyperparameter tuning — pilot results

Date: 2026-12-09. Environment: LunarLander-v3, no wind. Training seed: 31415.
Requested budget: 1,000,000 environment steps, checkpoints every 50,000 steps,
20 pilot validation episodes per checkpoint (seeds 40000–40019). Monte Carlo may
slightly exceed the budget to finish an episode. No final test seeds were used for tuning.

## Experiments

- Default: decay_fraction 0.8; alpha 0.1 (Q-learning/SARSA) and 0.05 (MC).
- A: decay_fraction 0.3 for all three; unchanged alpha.
- B: Q-learning alpha 0.05 with decay_fraction 0.8; SARSA alpha 0.05 with decay_fraction 0.3; MC alpha 0.02 with decay_fraction 0.3.
- C: Q-learning uses B parameters; SARSA and MC use A parameters. Common discretisation bounds changed from ±2 to ±1 for vx and angular_velocity, and to [-1.5, 1] for vy. Bins remain 5.

| Algorithm | Stage | Mean return (last 5 checkpoints) | Success (last 5) | Best checkpoint mean | Final checkpoint mean | Successful validation episodes |
|---|---|---:|---:|---:|---:|---:|
| q_learning | Default | -6.94 | 6% | 75.23 | -34.66 | 6/400 |
| q_learning | A | -16.28 | 0% | 46.44 | 32.93 | 5/400 |
| q_learning | B | 1.30 | 6% | 62.38 | -17.69 | 10/400 |
| q_learning | C | -54.85 | 0% | 30.19 | -20.43 | 1/400 |
| sarsa | Default | -14.43 | 12% | 24.93 | 24.93 | 14/400 |
| sarsa | A | 4.32 | 12% | 72.00 | 19.13 | 24/400 |
| sarsa | B | 12.26 | 1% | 112.63 | 56.90 | 2/400 |
| sarsa | C | -184.03 | 3% | -78.64 | -238.81 | 8/400 |
| monte_carlo | Default | -70.76 | 0% | -47.19 | -47.19 | 0/400 |
| monte_carlo | A | -65.21 | 0% | -55.53 | -56.40 | 0/400 |
| monte_carlo | B | -71.04 | 0% | -51.68 | -95.26 | 0/400 |
| monte_carlo | C | -50.21 | 0% | -36.70 | -60.59 | 0/400 |

## Selection after stages A–C

Success is a landing outcome, not a reward threshold. Prefer higher last-five
success rate when the reward and landing metrics disagree, and use mean return
as a secondary criterion. Retain a shared discretisation for a controlled
comparison of tabular methods.

- Q-learning: B (alpha 0.05, decay_fraction 0.8).
- SARSA: A (alpha 0.1, decay_fraction 0.3). B raises return but reduces success from 12% to 1%.
- Monte Carlo: A (alpha 0.05, decay_fraction 0.3) under the shared original bounds. C improves return but still has zero successful landings.
- C is rejected as the shared representation: Q-learning and SARSA deteriorate; MC improvement is recorded.

```yaml
tabular:
  discretization:
    low:  [-1.0, -0.2, -2.0, -2.0, -1.0, -2.0]
    high: [ 1.0,  1.5,  2.0,  2.0,  1.0,  2.0]
  common: {gamma: 0.99, epsilon_start: 1.0, epsilon_final: 0.05, decay_fraction: 0.3, bins: 5}
  monte_carlo: {alpha: 0.05}
  sarsa:       {alpha: 0.1}
  q_learning:  {alpha: 0.05, decay_fraction: 0.8}
```

## Limitations of the 1M pilots

Single training seed; repeated validation seeds across checkpoints are not independent
replications. Calibration used 50 episodes without wind. Exact clipping at the
proposed new bounds was not measured. Increased visited-state counts in C may
contribute to fewer updates per state, but causation has not been established.
The selection is conditional on the 1M budget: changing the budget also changes
the absolute epsilon decay schedule. The team subsequently agreed on a shared 3M budget; see Stage D below.


## Stage D — shared 3M budget (2026-12-10)

All three selected tabular configurations were trained from scratch on the same
pilot training seed (31415), without wind. The 3M runs used 60 checkpoints and
20 pilot validation episodes per checkpoint. The requested budget was 3,000,000
steps; Monte Carlo completed its last episode, reaching 3,000,025 steps.

| Algorithm | 1M last-five return | 3M last-five return | 1M last-five success | 3M last-five success | 3M best mean | 3M final mean | 3M final success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 1.30 | 57.41 | 6% | 8% | 95.01 | 88.34 | 15% |
| SARSA | 4.32 | 46.98 | 12% | 7% | 115.74 | 39.76 | 10% |
| Monte Carlo | -65.21 | -92.46 | 0% | 0% | -39.13 | -100.11 | 0% |

| Algorithm | Best checkpoint (steps) | Training time (s) | Validation time (s) | Visited states | Successful validation episodes |
|---|---:|---:|---:|---:|---:|
| Q-learning | 2,450,000 | 190.827 | 12.811 | 4,761 | 34/1,200 |
| SARSA | 2,150,000 | 209.548 | 15.635 | 4,735 | 56/1,200 |
| Monte Carlo | 2,400,012 | 180.132 | 6.526 | 4,577 | 0/1,200 |

Mean return over consecutive blocks of 20 checkpoints:

| Algorithm | First 20 | Second 20 | Last 20 |
|---|---:|---:|---:|
| Q-learning | -147.21 | -64.80 | 25.42 |
| SARSA | -184.61 | 36.68 | 36.58 |
| Monte Carlo | -137.44 | -78.05 | -71.17 |

The increased budget improved late-checkpoint mean returns for Q-learning and
SARSA, but SARSA's late-checkpoint landing success declined. Monte Carlo had
no successful landings at either budget and a worse late-checkpoint mean return
at 3M. These are descriptive pilot observations, not evidence of statistical
significance. The budget change also stretches the epsilon decay schedule
(Q-learning: 2.4M; SARSA/MC: 0.9M), so this comparison is not an isolated
training-budget ablation.

## Tabular configuration freeze and E1 protocol

Recommendation: retain the selected A–C tabular settings above and the team's
agreed 3M requested environment-step budget for all five learning algorithms.
Random and Heuristic are untrained baselines. No further tuning is recommended
for the tabular methods unless an implementation issue is identified. Freeze
`protocol.main_steps: 3000000` and the selected `tabular` section in the shared
`configs/default.yaml`, preserving Participant B's deep RL settings. Participant
B must separately confirm their final DQN/PPO configuration and budget checks.

E1 training seeds: 42, 123, 2026; main validation seeds: 30000–30019; final test
seeds: 10000–10099. Wind: none; tabular bins: 5. Use final models for the primary
comparison and report mean and sample standard deviation across training seeds.
Keep tagged pilot runs out of E1 summaries and learning curves. Do not use final
test results for further hyperparameter selection. E1 has not yet been executed
as part of this analysis.
