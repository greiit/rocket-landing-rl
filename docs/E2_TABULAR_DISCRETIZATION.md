# E2 — State discretization study (tabular agents)

## Protocol

Three algorithms (Monte Carlo, SARSA, Q-learning), 3, 5, and 7 bins per continuous dimension, three training seeds (42, 123, 2026), no wind, nominal budget of 3,000,000 environment steps per model. The nine bins=5 models from E1 were reused; 18 additional models were evaluated. Each model has 100 test episodes (seeds 10000–10099). Metrics are aggregated per model, then across training seeds (sample SD).

## Verified evaluation results

The supplied evaluation CSV contains 5,800 rows across E1–E3, with no duplicate (run_id, eval_wind, eval_seed) keys. The first 4,000 rows exactly match the previous E3 CSV. E2 uses 2,700 no-wind episodes, including 900 reused from E1. Recomputed means and sample SDs of reward and success match the summary. Training times and coverage below come from the supplied summary; the new training logs were not supplied.

| Algorithm | Bins | Mean return ± SD | Success % ± SD | Crash % | State-action coverage % | Mean training seconds |
|---|---:|---:|---:|---:|---:|---:|
| monte_carlo | 3 | -111.52 ± 76.21 | 0.00 ± 0.00 | 96.00 | 25.31 | 179.24 |
| monte_carlo | 5 | -75.92 ± 21.97 | 0.00 ± 0.00 | 100.00 | 6.15 | 180.99 |
| monte_carlo | 7 | -41.12 ± 5.62 | 0.00 ± 0.00 | 99.67 | 1.88 | 181.36 |
| q_learning | 3 | -206.32 ± 113.79 | 0.00 ± 0.00 | 72.00 | 25.08 | 190.07 |
| q_learning | 5 | 54.78 ± 29.93 | 4.00 ± 3.61 | 68.67 | 6.01 | 193.76 |
| q_learning | 7 | 74.38 ± 30.21 | 14.00 ± 2.00 | 46.67 | 2.31 | 191.18 |
| sarsa | 3 | -84.71 ± 10.81 | 0.00 ± 0.00 | 97.33 | 26.19 | 185.15 |
| sarsa | 5 | 32.42 ± 26.13 | 9.67 ± 2.08 | 74.00 | 5.83 | 187.80 |
| sarsa | 7 | 54.26 ± 12.07 | 9.33 ± 3.51 | 55.67 | 2.13 | 196.43 |

## Per-seed test results

| Algorithm | Bins | Training seed | Mean return | Success % | Crash % |
|---|---:|---:|---:|---:|---:|
| monte_carlo | 3 | 42 | -75.19 | 0 | 100 |
| monte_carlo | 3 | 123 | -199.11 | 0 | 88 |
| monte_carlo | 3 | 2026 | -60.28 | 0 | 100 |
| monte_carlo | 5 | 42 | -56.51 | 0 | 100 |
| monte_carlo | 5 | 123 | -99.78 | 0 | 100 |
| monte_carlo | 5 | 2026 | -71.46 | 0 | 100 |
| monte_carlo | 7 | 42 | -35.02 | 0 | 99 |
| monte_carlo | 7 | 123 | -46.09 | 0 | 100 |
| monte_carlo | 7 | 2026 | -42.25 | 0 | 100 |
| q_learning | 3 | 42 | -75.24 | 0 | 96 |
| q_learning | 3 | 123 | -264.00 | 0 | 51 |
| q_learning | 3 | 2026 | -279.71 | 0 | 69 |
| q_learning | 5 | 42 | 20.34 | 3 | 82 |
| q_learning | 5 | 123 | 74.48 | 1 | 62 |
| q_learning | 5 | 2026 | 69.53 | 8 | 62 |
| q_learning | 7 | 42 | 104.74 | 16 | 44 |
| q_learning | 7 | 123 | 44.32 | 12 | 48 |
| q_learning | 7 | 2026 | 74.08 | 14 | 48 |
| sarsa | 3 | 42 | -74.34 | 0 | 96 |
| sarsa | 3 | 123 | -83.90 | 0 | 98 |
| sarsa | 3 | 2026 | -95.91 | 0 | 98 |
| sarsa | 5 | 42 | 8.82 | 8 | 75 |
| sarsa | 5 | 123 | 27.94 | 9 | 74 |
| sarsa | 5 | 2026 | 60.51 | 12 | 73 |
| sarsa | 7 | 42 | 64.94 | 9 | 59 |
| sarsa | 7 | 123 | 41.17 | 13 | 56 |
| sarsa | 7 | 2026 | 56.69 | 6 | 52 |

## Interpretation

- Q-learning: increasing bins from 5 to 7 increased mean reward by 19.60 and success by 10 percentage points (12/300 to 42/300); all three training seeds had higher success rates. Crash rate fell by 22 percentage points. Reward did not improve for every seed.
- SARSA: increasing bins from 5 to 7 increased mean reward by 21.84 and reduced crash rate by 18.33 percentage points; success changed from 29/300 to 28/300.
- Monte Carlo: mean return increased with bins, but no successful landings were observed in any of the 900 E2 test episodes.
- The state space has 4*bins^6 states and four actions per state. The respective Q-table sizes are 11,664, 250,000 and 1,882,384 entries. Relative coverage decreases as the representation expands; this does not imply that fewer distinct pairs were visited. Coarse state aliasing is one plausible explanation for poor bins=3 performance.
- The summary reports no model reaching the mean validation return threshold of 200. Reported training time for the 18 new runs sums to 56.17 minutes, excluding validation and testing.

## Decision and limitations

Keep bins=5 for the preregistered E1/E3 comparison; report bins=7 as a separate E2 result, not a replacement selected after seeing test data. E2 was evaluated without wind, so no robustness claim is justified for bins=7. Three training seeds support descriptive comparisons, not strong significance claims. The new model weights, training logs and configs were not supplied for independent verification. No further tabular training is required by the project plan.

Source files: `results/eval/e2_summary.csv`, `results/eval/episodes.csv`, `results/figures/discretization_study.png`.
