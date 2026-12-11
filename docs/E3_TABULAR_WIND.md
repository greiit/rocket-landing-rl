# E3 — Wind Robustness: Tabular Agents and Random Baseline

## Protocol and integrity

Final E1 policies trained without wind for 3,000,000 target environment transitions (seeds 42, 123, 2026; 5 bins) were evaluated without further training. Each policy and the Random baseline were evaluated on 100 episodes per wind condition (test seeds 10000–10099). The input `episodes(1).csv` contains 4,000 rows, 40 run/wind groups, no duplicate (run_id, eval_wind, eval_seed) keys, and complete test seed sets. The 1,000 no-wind rows exactly match the preceding E1 evaluation CSV. Wind preset parameters are defined in the original project plan; the evaluation CSV records preset names, not numerical simulator settings.

## Results by algorithm and wind

Return and success are aggregated over three model-level means for each learned algorithm. SD is the sample standard deviation across training seeds, not a confidence interval. Random has a single baseline run, so seed-level SD is not applicable.

| Agent | Wind | Mean return ± SD | Success % ± SD (pp) | Crash % | Mean length | Main engine steps | Side engine steps |
|---|---|---:|---:|---:|---:|---:|---:|
| Q-learning | none | 54.78 ± 29.93 | 4.00 ± 3.61 | 68.67 | 255.84 | 93.91 | 113.21 |
| Q-learning | weak | 49.14 ± 28.93 | 7.33 ± 5.13 | 67.33 | 254.24 | 88.60 | 123.24 |
| Q-learning | moderate | -15.05 ± 6.56 | 2.33 ± 2.08 | 81.00 | 208.10 | 79.51 | 95.18 |
| Q-learning | strong | -57.42 ± 16.00 | 1.33 ± 0.58 | 88.00 | 170.89 | 69.08 | 76.97 |
| SARSA | none | 32.42 ± 26.13 | 9.67 ± 2.08 | 74.00 | 215.98 | 91.00 | 84.08 |
| SARSA | weak | 15.92 ± 28.46 | 10.00 ± 4.58 | 79.00 | 208.39 | 88.82 | 85.55 |
| SARSA | moderate | -9.83 ± 26.33 | 6.67 ± 3.06 | 83.33 | 184.07 | 78.49 | 78.47 |
| SARSA | strong | -62.60 ± 39.71 | 4.00 ± 3.61 | 89.00 | 154.45 | 65.23 | 69.15 |
| Monte Carlo | none | -75.92 ± 21.97 | 0.00 ± 0.00 | 100.00 | 82.13 | 21.38 | 48.76 |
| Monte Carlo | weak | -79.08 ± 21.36 | 0.00 ± 0.00 | 100.00 | 83.34 | 22.23 | 49.16 |
| Monte Carlo | moderate | -84.74 ± 13.70 | 0.00 ± 0.00 | 99.67 | 84.05 | 22.01 | 49.94 |
| Monte Carlo | strong | -93.18 ± 6.56 | 0.00 ± 0.00 | 99.00 | 84.72 | 22.21 | 50.79 |
| Random | none | -160.57 | 0.00 | 90.00 | 90.50 | 23.03 | 44.61 |
| Random | weak | -192.08 | 0.00 | 90.00 | 89.32 | 22.56 | 44.12 |
| Random | moderate | -232.69 | 0.00 | 88.00 | 88.06 | 22.34 | 43.53 |
| Random | strong | -284.81 | 0.00 | 85.00 | 85.67 | 21.59 | 42.29 |

## Per-model results

| Agent | Training seed | Wind | Mean return | Success % | Crash % |
|---|---:|---|---:|---:|---:|
| Q-learning | 123 | none | 74.48 | 1 | 62 |
| Q-learning | 123 | weak | 42.61 | 3 | 68 |
| Q-learning | 123 | moderate | -19.96 | 0 | 86 |
| Q-learning | 123 | strong | -46.84 | 2 | 87 |
| Q-learning | 2026 | none | 69.53 | 8 | 62 |
| Q-learning | 2026 | weak | 80.78 | 13 | 54 |
| Q-learning | 2026 | moderate | -17.60 | 3 | 79 |
| Q-learning | 2026 | strong | -49.59 | 1 | 82 |
| Q-learning | 42 | none | 20.34 | 3 | 82 |
| Q-learning | 42 | weak | 24.04 | 6 | 80 |
| Q-learning | 42 | moderate | -7.60 | 4 | 78 |
| Q-learning | 42 | strong | -75.83 | 1 | 95 |
| SARSA | 123 | none | 27.94 | 9 | 74 |
| SARSA | 123 | weak | 15.56 | 9 | 79 |
| SARSA | 123 | moderate | 13.89 | 10 | 76 |
| SARSA | 123 | strong | -27.53 | 7 | 87 |
| SARSA | 2026 | none | 60.51 | 12 | 73 |
| SARSA | 2026 | weak | 44.56 | 15 | 74 |
| SARSA | 2026 | moderate | -5.22 | 6 | 88 |
| SARSA | 2026 | strong | -54.56 | 5 | 88 |
| SARSA | 42 | none | 8.82 | 8 | 75 |
| SARSA | 42 | weak | -12.35 | 6 | 84 |
| SARSA | 42 | moderate | -38.17 | 4 | 86 |
| SARSA | 42 | strong | -105.72 | 0 | 92 |
| Monte Carlo | 123 | none | -99.78 | 0 | 100 |
| Monte Carlo | 123 | weak | -101.11 | 0 | 100 |
| Monte Carlo | 123 | moderate | -99.34 | 0 | 99 |
| Monte Carlo | 123 | strong | -100.37 | 0 | 98 |
| Monte Carlo | 2026 | none | -71.46 | 0 | 100 |
| Monte Carlo | 2026 | weak | -77.67 | 0 | 100 |
| Monte Carlo | 2026 | moderate | -82.71 | 0 | 100 |
| Monte Carlo | 2026 | strong | -91.66 | 0 | 100 |
| Monte Carlo | 42 | none | -56.51 | 0 | 100 |
| Monte Carlo | 42 | weak | -58.47 | 0 | 100 |
| Monte Carlo | 42 | moderate | -72.16 | 0 | 100 |
| Monte Carlo | 42 | strong | -87.51 | 0 | 99 |
| Random | N/A | none | -160.57 | 0 | 90 |
| Random | N/A | weak | -192.08 | 0 | 90 |
| Random | N/A | moderate | -232.69 | 0 | 88 |
| Random | N/A | strong | -284.81 | 0 | 85 |

## Interpretation

- Q-learning has the highest mean return at none, weak and strong wind among these four agents; SARSA has the highest mean return at moderate wind. All trained agents outperform Random in mean return at every wind preset.
- SARSA has the highest success rate at all four wind levels, with 91 successes versus 45 for Q-learning across 1,200 episodes each. Monte Carlo and Random have no successes.
- Strong versus no wind reduces mean return by 112.20 (Q-learning), 95.02 (SARSA), 17.26 (Monte Carlo) and 124.25 (Random). The small decline for Monte Carlo does not imply useful robustness: its success rate remains zero.
- Strong-wind success is 1.33% for Q-learning and 4.00% for SARSA. The increase under weak wind is descriptive only; it does not establish a beneficial causal effect.
- Engine activation counts measure actions, not physical fuel mass. Shorter episodes may reflect early failure rather than efficiency.

## Figures

- [Mean return by wind](../results/figures/e3_tabular_reward.png)
- [Success rate by wind](../results/figures/e3_tabular_success.png)
- [Success heatmap](../results/figures/e3_tabular_success_heatmap.png)

## Limitations and next steps

Three independent training seeds are insufficient for strong statistical claims. Test seeds are reused across wind conditions, so the conditions are paired rather than independent. Results are based on final models and the recorded outcome classifier. No test-driven hyperparameter changes should be made. This completes Participant A’s E3 portion; DQN, PPO and Heuristic results are still required for the full seven-agent comparison. E2 is a planned extension; E4 (wind-trained DQN and PPO) is assigned to Participant B in the original project plan.
