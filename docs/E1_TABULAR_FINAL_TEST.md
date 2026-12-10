# E1 — Independent final test: tabular agents and Random baseline

Status: complete for the three tabular algorithms and Random. DQN, PPO and Heuristic are pending integration.

## Protocol and integrity checks

Source: `results/eval/episodes.csv` (uploaded as `episodes.csv`). The file contains 1,000 episodes: nine untagged final E1 runs (3M requested environment steps, bins=5, no training wind, training seeds 42/123/2026) and one Random baseline. Every run contains exactly the 100 distinct test seeds 10000–10099 under no evaluation wind. No duplicate (run_id, eval_wind, eval_seed) keys were found. Weights were not independently inspected.

Means are calculated per model and then averaged across training seeds; SD is sample SD (ddof=1) across model means or model-level rates. Random is one baseline, not three trained models. Rates are percentages; SD of a rate is in percentage points.

## Aggregate test results

| Algorithm | Models | Episodes | Mean return ± SD | Success % ± SD | Crash % | Mean length | Main engine steps | Side engine steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 3 | 300 | 54.78 ± 29.93 | 4.00 ± 3.61 | 68.67 | 255.84 | 93.91 | 113.21 |
| SARSA | 3 | 300 | 32.42 ± 26.13 | 9.67 ± 2.08 | 74.00 | 215.98 | 91.00 | 84.08 |
| Monte Carlo | 3 | 300 | -75.92 ± 21.97 | 0.00 ± 0.00 | 100.00 | 82.13 | 21.38 | 48.76 |
| Random | 1 | 100 | -160.57 (SD across seeds N/A) | 0.00 (SD across seeds N/A) | 90.00 | 90.50 | 23.03 | 44.61 |

Random episode-level return SD: 94.34 (not comparable to between-training-seed SD). Engine activation counts are proxy metrics, not measured fuel mass.

## Per-run results

| Algorithm | Training seed | Mean return | Episode return SD | Success % | Crash % | Mean length |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 42 | 20.34 | 115.79 | 3 | 82 | 197.43 |
| Q-learning | 123 | 74.48 | 129.47 | 1 | 62 | 240.51 |
| Q-learning | 2026 | 69.53 | 99.12 | 8 | 62 | 329.58 |
| SARSA | 42 | 8.82 | 129.88 | 8 | 75 | 232.67 |
| SARSA | 123 | 27.94 | 131.65 | 9 | 74 | 185.85 |
| SARSA | 2026 | 60.51 | 121.46 | 12 | 73 | 229.41 |
| Monte Carlo | 42 | -56.51 | 22.38 | 0 | 100 | 76.33 |
| Monte Carlo | 123 | -99.78 | 67.44 | 0 | 100 | 83.54 |
| Monte Carlo | 2026 | -71.46 | 59.76 | 0 | 100 | 86.51 |
| Random | N/A | -160.57 | 94.33 | 0 | 90 | 90.50 |

## Outcome counts

| Algorithm | Success | Crash | Out of bounds | Timeout | Other | Total |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 12 | 206 | 0 | 16 | 66 | 300 |
| SARSA | 29 | 222 | 5 | 2 | 42 | 300 |
| Monte Carlo | 0 | 300 | 0 | 0 | 0 | 300 |
| Random | 0 | 90 | 10 | 0 | 0 | 100 |

## Interpretation and limitations

- Q-learning achieved the highest mean test return (54.78) and lowest crash rate (68.67%) of the tested agents. SARSA achieved the highest strict landing success (9.67%; 29/300 vs Q-learning 12/300). Monte Carlo improved return relative to Random but had 300/300 crashes and no successful landings. None of the tested agents is a reliable lander.
- Final validation means (Q-learning 75.70, SARSA 40.11, MC -76.76) and independent test means (54.78, 32.42, -75.92) preserve the reward ordering; validation and test use different episode sets. Q-learning final reward SD across seeds rises from 2.69 to 29.93.
- A positive return is not a guarantee of a successful landing. The project outcome classifier requires termination at rest, both legs touching and location over the landing pad; crash, timeout, out-of-bounds and other are distinct.
- Three training seeds are too few for strong statistical claims; episode-level variation is not a substitute for variability across trained models. No retuning or model selection using the held-out test set.
- Full E1 must include DQN, PPO and Heuristic from Participant B. Preserve the unmodified test CSV for reproducibility.

## Next: E3 wind robustness

Evaluate the same nine final E1 models and Random at weak, moderate and strong wind using test seeds 10000–10099; reuse the no-wind evaluations. This adds 3,000 episodes to the current 1,000. Wind presets are simulator parameters, not m/s. Compute paired per-model drops (no-wind minus wind) in mean return and success rate (percentage points), then aggregate over training seeds. Do not include pilot seed 31415, tagged runs, or best-checkpoint models. The original E3 runner filters by budget and algorithm but does not exclude tagged pilots, so explicitly select E1 model IDs or fix that filter before use.
