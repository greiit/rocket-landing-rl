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

## Selection (provisional until the shared main budget is agreed)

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

## Limitations and next steps

Single training seed; repeated validation seeds across checkpoints are not independent
replications. Calibration used 50 episodes without wind. Exact clipping at the
proposed new bounds was not measured. Increased visited-state counts in C may
contribute to fewer updates per state, but causation has not been established.
The selection is conditional on the 1M budget: changing the budget also changes
the absolute epsilon decay schedule. Agree on a common budget with participant B
before freezing configuration and executing E1 with training seeds 42, 123, 2026,
validation seeds 30000–30019 and final test seeds 10000–10099.
