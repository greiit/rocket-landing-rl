# E1 — Tabular algorithm comparison: validation results

Status: all nine training runs completed; independent final testing pending. Source: `E1_tabular_results.zip` (nine run folders, each with config, metadata, validation, training episodes and coverage).

## Protocol

- LunarLander, no wind, original discretization bounds, five bins per continuous observation dimension.
- Requested budget: 3,000,000 environment steps per run; training seeds 42, 123, 2026.
- Validation seeds: 30000–30019, 20 episodes at each of 60 aligned checkpoints per run (50,000-step interval). MC completed the last episode, overshooting the budget by 12–58 steps.
- Final independent test seeds: 10000–10099; not evaluated in the uploaded archive.
- Metrics below are validation results, not test results. SD is sample standard deviation across three training seeds. Last-five metrics use the last five checkpoints (100 episodes per run), reusing the validation seeds across checkpoints.
- Final models, not the best validation checkpoints, are the primary evaluation target.

## Aggregate validation results

| Algorithm | Final return (mean ± SD) | Last-five return (mean ± SD) | Mean best checkpoint return | Final success (%) | Last-five success (%) | Final crash (%) | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 75.70 ± 2.69 | 48.08 ± 16.46 | 102.01 | 3.33 | 8.33 | 60.00 | 193.76 |
| SARSA | 40.11 ± 28.79 | 17.37 ± 3.72 | 91.68 | 6.67 | 6.00 | 75.00 | 187.80 |
| Monte Carlo | -76.76 ± 23.04 | -69.09 ± 2.65 | -30.00 | 0.00 | 0.00 | 100.00 | 180.99 |

## Per-seed results

| Algorithm | Seed | Final return | Last-five return | Best return | Best step | Final success (%) | Final crash (%) | State coverage (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 42 | 76.11 | 64.14 | 132.12 | 2,950,000 | 0 | 60 | 7.70 |
| Q-learning | 123 | 72.84 | 31.25 | 72.84 | 3,000,000 | 0 | 65 | 7.69 |
| Q-learning | 2026 | 78.16 | 48.85 | 101.07 | 2,850,000 | 10 | 55 | 7.50 |
| SARSA | 42 | 10.86 | 13.48 | 73.49 | 1,650,000 | 5 | 85 | 7.43 |
| SARSA | 123 | 68.43 | 17.74 | 72.22 | 2,150,000 | 5 | 65 | 7.61 |
| SARSA | 2026 | 41.04 | 20.89 | 129.32 | 2,050,000 | 10 | 75 | 7.42 |
| Monte Carlo | 42 | -51.53 | -66.47 | -24.50 | 1,750,035 | 0 | 100 | 7.58 |
| Monte Carlo | 123 | -96.70 | -71.76 | -24.28 | 1,000,076 | 0 | 100 | 7.43 |
| Monte Carlo | 2026 | -82.05 | -69.04 | -41.21 | 2,900,058 | 0 | 100 | 7.52 |

## Final validation outcomes (60 episodes per algorithm)

| Algorithm | Success | Crash | Out of bounds | Timeout | Other |
|---|---:|---:|---:|---:|---:|
| Q-learning | 2 | 36 | 0 | 5 | 17 |
| SARSA | 4 | 45 | 1 | 0 | 10 |
| Monte Carlo | 0 | 60 | 0 | 0 | 0 |

## Interpretation

- Q-learning had the highest final validation return and the smallest between-seed SD at the final checkpoint. SARSA first reached a positive cross-seed mean at 950k steps; Q-learning at 2.4M. These are first crossings, not proof of sustained convergence or algorithm-only effects (epsilon schedules differ).
- SARSA achieved 149 successful validation episodes across all checkpoints, Q-learning 75, and MC 2. At the final checkpoint, the counts were 4, 2 and 0 respectively, out of 60 per method. These are repeated validation observations, not independent final-test trials.
- Monte Carlo never reached a positive mean validation return across seeds and remained weak despite the increased budget. No method reached the predeclared mean-return threshold of 200 at any individual validation checkpoint.
- Reward is not equivalent to successful landing: the outcome classifier requires rest, both legs contacting the ground and position over the landing pad. Other non-success outcomes remain distinct from crashes.
- Three seeds and a small reused validation set limit statistical inference. Do not adjust hyperparameters or select a seed using the final test set.
- Training plus validation time across the nine runs was 1,787.957 s (29.80 min). Model weights and independent evaluation logs were not included in the archive and were not independently verified.

## Next steps

Evaluate all nine final models and Random baseline under no wind on test seeds 10000–10099. Participant B supplies DQN, PPO and Heuristic for complete E1. Reuse the no-wind tests for mandatory E3; evaluate weak, moderate and strong wind with the same final models and test seeds. E2 and E4 are optional extensions according to PROJECT_PLAN.md.
