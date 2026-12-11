# Rocket Landing RL

**Comparative study of classical and deep reinforcement learning for autonomous lunar-lander landing under wind disturbances.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) ![Gymnasium](https://img.shields.io/badge/Environment-LunarLander--v3-44546A) ![Stable-Baselines3](https://img.shields.io/badge/Deep_RL-Stable--Baselines3-44546A)

| Agents | Trained experimental policies | Unique final-test episodes | Experiments |
|:---:|:---:|:---:|:---:|
| 7 | 39 | 11,000 | E1–E4 |

## Overview

This project investigates how learning algorithms, state representation and wind disturbances affect autonomous landing in the two-dimensional Gymnasium `LunarLander-v3` environment. It compares three NumPy-based tabular methods (Monte Carlo control, SARSA and Q-learning), two deep RL methods (DQN and PPO using Stable-Baselines3), and two untrained baselines (Random and the built-in Heuristic controller).

The five learning algorithms were evaluated using independently trained policies and a common final-test protocol. The main experimental runs are complete; the results can be explored without retraining in the [final comparison notebook](notebooks/10_final_comparison.ipynb).

## Final Research Report

[Download the full research report](reports/Rocket_Landing_RL_Final_Report.docx)

## Simulation gallery

### Tabular vs deep reinforcement learning

![Q-learning vs DQN, no wind](videos/ql_vs_dqn.gif)

*Q-learning (7 bins, 3M training steps) versus DQN (1M training steps), no wind, training seed 42 and evaluation seed 10006.*

### Wind disturbances and robust training

![DQN vs PPO under strong wind](videos/dqn_vs_ppo.gif)

*DQN versus PPO, both trained without wind, evaluated under strong wind (seed 10006).*

![DQN trained without wind vs DQN trained with moderate wind](videos/dqn_robust_comparison.gif)

*Left: DQN trained without wind. Right: DQN trained with moderate wind. Both are evaluated under strong wind, with the same evaluation seed.*

More demonstrations: [Q-learning vs Random](videos/ql_dashboard.gif) · [Q-learning vs Random under strong wind](videos/ql_wind_dashboard.gif) · [Q-learning: 3 vs 7 bins](videos/ql_bins3_vs_bins7.gif).

These are illustrative individual episodes, not aggregate evidence of superiority. All quantitative conclusions below use the complete evaluation data.

## Experimental protocol

| Setting | Value |
|---|---|
| Environment | `LunarLander-v3`, discrete actions, Box2D |
| State | 8 observations: position, velocity, angle, angular velocity, two leg contacts |
| Actions | No thrust, left engine, main engine, right engine |
| Episode limit | 1,000 environment steps |
| Training seeds | 42, 123, 2026 |
| Validation seeds | 30000–30019; approximately every 50,000 steps |
| Final-test seeds | 10000–10099 (100 episodes per policy and condition) |
| Tabular budget | 3,000,000 requested environment steps per run |
| Deep RL budget | 1,000,000 requested environment steps per run |
| Policy selection | Final checkpoint for the main comparisons |
| Aggregation | Mean and sample SD across three training seeds; baselines have no training-seed SD |

Due to computational constraints, the tabular and deep agents use different training budgets. Final-policy comparisons are therefore resource-constrained rather than equal-budget algorithm comparisons. Learning curves are also compared over the common first-million-step interval. This interval is a prefix of the 3M tabular runs, not a separate experiment with independently retuned 1M schedules. Actual step counts may slightly exceed the requested budgets for episode-based Monte Carlo and rollout-based PPO.

### Wind presets

| Level | Wind power | Turbulence power |
|---|---:|---:|
| None | 0 | 0 |
| Weak | 5 | 0.5 |
| Moderate | 10 | 1.0 |
| Strong | 15 | 1.5 |

Values are simulator units, not physical wind speeds. A successful landing requires termination at rest, both legs in contact and position over the landing pad, without a crash or out-of-bounds termination. Reward ≥ 200 is **not** the success criterion. See [`environment/outcome.py`](environment/outcome.py).

## Results

### E1 — Algorithm comparison

Final policies trained without wind; tabular models use 5 bins per continuous state dimension.

| Agent | Budget | Mean test return ± SD | Landing success | Crash rate |
|---|---:|---:|---:|---:|
| Random | Untrained | −160.57 | 0.00% | 90.00% |
| Heuristic | Untrained | **253.89** | 62.00% | **1.00%** |
| Monte Carlo | 3M | −75.92 ± 21.97 | 0.00% | 100.00% |
| SARSA | 3M | 32.42 ± 26.13 | 9.67% | 74.00% |
| Q-learning | 3M | 54.78 ± 29.93 | 4.00% | 68.67% |
| DQN | 1M | 212.36 ± 25.78 | **67.00%** | 12.00% |
| PPO | 1M | 206.58 ± 57.65 | 49.67% | 15.67% |

![E1 final comparison](results/figures/final_e1_comparison.png)

The Heuristic controller achieves the highest mean return, whereas DQN achieves the highest landing success rate among these E1 policies. The deep agents outperform the evaluated tabular agents on both return and success despite using fewer environment steps. This observation applies to the selected configurations; it does not isolate algorithm choice from representation or training schedule.

### Learning progress — common first 1M steps

![Learning curves on the common first-million-step interval](results/figures/final_learning_common_1m.png)

The shaded uncertainty regions represent variation across training seeds, not confidence intervals. See also the [full-budget learning curves](results/figures/final_learning_full.png).

### E2 — State discretisation

![E2 discretisation study](results/figures/final_e2_discretization.png)

Increasing resolution from 5 to 7 bins improves Q-learning's landing success from 4% to 14% and mean return from 54.78 to 74.38. SARSA improves mean return but has a similar landing success rate (9.67% versus 9.33%). Monte Carlo improves return without successful final-test landings. The proportion of visited state–action pairs decreases as the table grows; coverage alone is not a measure of policy quality. E1 and E3 retain the originally selected 5-bin configuration.

### E3 — Wind robustness

![E3 wind robustness](results/figures/final_e3_wind.png)

All learned agents in E3 were trained without wind. Under strong wind, PPO achieves the highest mean return (105.46) and landing success (22.67%) in this group. Most agents deteriorate as disturbances increase.

### E4 — Robust training

![E4 robust training](results/figures/final_e4_robust_training.png)

| Algorithm | Training wind | Strong-wind return | Strong-wind success |
|---|---|---:|---:|
| DQN | None | 77.01 | 20.33% |
| DQN | Moderate | 119.39 | 17.67% |
| PPO | None | 105.46 | 22.67% |
| PPO | Moderate | 150.58 | 22.00% |

Moderate-wind training improves mean return under strong wind for both deep methods, but does not increase their strong-wind landing success. Reporting return and landing success separately is therefore essential.

## Installation

Python 3.11 is recommended. The following commands assume Windows PowerShell and a terminal in the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install swig
python -m pip install -r requirements.txt
python -m pip install notebook ipykernel pillow
python -m pip check
python -m pytest -v
```

For optional MP4 export: `python -m pip install imageio imageio-ffmpeg`.

## Quick start — analyse without training

1. Open `notebooks/10_final_comparison.ipynb` in VS Code or Jupyter.
2. Select the `.venv` Python kernel.
3. Run all cells. The notebook uses `results/eval/episodes_combined.csv` and the accompanying analysis CSVs; it does not train agents.

Alternatively, start Jupyter with `python -m notebook`.

| Notebook | Purpose |
|---|---|
| [01 — Hyperparameter tuning](notebooks/01_hyperparameter_tuning.ipynb) | Tabular pilot experiments |
| [02 — Main experiments](notebooks/02_main_experiments.ipynb) | Tabular experiment execution and analysis |
| [03 — Landing demo](notebooks/03_landing_demo.ipynb) | Saved-policy replay |
| [06 — DQN tuning](notebooks/06_dqn_fast_tuning.ipynb) | Deep RL tuning analysis |
| [07 — PPO tuning](notebooks/07_ppo_fast_tuning.ipynb) | Deep RL tuning analysis |
| [08 — PPO robust training](notebooks/08_ppo_robust_training.ipynb) | E4 analysis |
| [09 — DQN robust training](notebooks/09_dqn_robust_training.ipynb) | E4 analysis |
| [10 — Final comparison](notebooks/10_final_comparison.ipynb) | Integrated E1–E4 analysis |

The final notebook is the recommended entry point. Training and evaluation flags in earlier notebooks should remain disabled unless intentionally rerunning experiments. The deep review notebooks require the corresponding saved training/pilot logs. Preserve the original deep training notebooks with the experimental archive.

## Reproduce or replay experiments

The complete model weights and training/pilot logs may be distributed separately because they are Git-ignored. Obtain the team's artifact archives and extract them into the repository root, preserving `models/`, `results/train/`, `results/pilot/` and model JSON sidecars. See [deep artifact documentation](docs/DEEP_ARTIFACTS.md). Do not overwrite the combined evaluation dataset or replace a teammate's artifacts. The distribution link for external archives must be supplied by the team before submission.

### Training examples (optional; existing results do not require retraining)

```powershell
python train.py --algo q_learning --seed 42 --steps 3000000 --bins 5 --wind none --config configs/default.yaml
python train.py --algo dqn --seed 42 --steps 1000000 --wind none --config configs/deep_selected_1m.yaml
python train.py --algo ppo --seed 42 --steps 1000000 --wind moderate --config configs/deep_selected_1m.yaml
```

Repeat with the other training seeds and selected algorithms when reproducing the experiment. The deep configuration records the selected hyperparameters; the original notebook logs and saved policies are the source of the reported deep results. Do not use the default 3M budget for DQN/PPO reproduction. Completed runs may be skipped by the training pipeline. Avoid `--overwrite` unless deliberately replacing a run after backing it up.

### Evaluate one saved policy

```powershell
python evaluate.py --algo q_learning --model models/q_learning__none__bins5__seed42__3m.npz --wind none --episodes 100 --seed-start 10000 --out results/eval/replay_check.csv
```

To evaluate the existing deep policies across all four wind levels with the shared evaluator:

```powershell
python -m tools.evaluate_deep_saved --algo dqn --train-wind both --baselines
python -m tools.evaluate_deep_saved --algo ppo --train-wind both
```

These commands evaluate rather than train. They write to `results/eval/deep/shared_10000_10099.csv`; historical evaluations using seeds 60000–60099 are kept separately and are not included in the final comparison.

### Generate a 2D demonstration

```powershell
New-Item -ItemType Directory -Force videos
python -m visualization.simulation_2d --algo q_learning --model models/q_learning__none__bins7__seed42__3m.npz --algo2 dqn --model2 models/dqn__none__seed42__1m.zip --wind none --seed 10006 --save-gif videos/ql_vs_dqn.gif --no-window
```

Omit `--no-window` to display the simulation window. Model files must be available locally. The dashboard displays the selected wind, reward, steps, actions, telemetry and terminal outcome.

## Repository layout

```text
algorithms/     Tabular and deep RL implementations
baselines/      Random and Heuristic agents
configs/        Frozen tabular and deep configurations; pilot settings
environment/    Environment factory, wind presets, discretisation, outcomes
experiments/    E1–E4 experiment helpers
notebooks/      Tuning, experiment analysis and demonstrations
models/         Saved policies and sidecars (external artifacts if ignored)
results/train/  Per-run training and validation logs
results/pilot/  Hyperparameter tuning artifacts
results/eval/   Raw evaluation episodes and final summary tables
results/figures/ Final comparison figures
visualization/  Plotting and 2D simulation dashboard
tools/          Calibration, verification and saved-model evaluation
tests/          Automated tests
videos/         GIF demonstrations
docs/           Experiment documentation and provenance
reports/        Final research report
```

## Data and reproducibility

- [Final integration and data provenance](docs/FINAL_INTEGRATION.md)
- [Combined evaluation dataset](results/eval/episodes_combined.csv) — 11,000 unique test episodes: 5,800 tabular/baseline records + 5,600 shared deep/baseline records − 400 repeated Random records.
- [E1 summary](results/eval/final_e1_summary.csv) · [E2 summary](results/eval/final_e2_summary.csv) · [E3 summary](results/eval/final_e3_summary.csv) · [E4 summary](results/eval/final_e4_summary.csv)
- [Learning curves](results/eval/final_learning_curves.csv) · [Training cost](results/eval/final_training_cost.csv)
- [Tabular tuning](docs/TABULAR_TUNING_3M.md) · [Deep artifacts](docs/DEEP_ARTIFACTS.md)
- [Original project plan](PROJECT_PLAN.md) — initial design; the final protocol above supersedes its initial budget assumptions.

## Limitations

- Unequal final training budgets and different exploration schedules limit direct causal comparisons; the common 1M prefix does not remove this limitation.
- Three independent training seeds provide descriptive variability, not strong statistical evidence of superiority.
- Tabular discretisation loses information, while deep policies use continuous observations; algorithm and representation effects are not fully separated.
- Wind is not directly observed, so the control problem is partially observable. Equal evaluation seeds provide comparable initial conditions, not necessarily identical trajectories across policies.
- Outcome classification uses simulator internals; reproduce with the recorded Gymnasium version. Cumulative return and successful landing are distinct metrics.
- The 2D LunarLander task is a simplified simulator, not a real-world rocket flight controller.

## Team contributions

| Participant | Main contributions |
|---|---|
| A | Common environment and evaluation pipeline, tabular agents, calibration and tuning, E1–E3 tabular experiments, 2D dashboard, final shared evaluation and integration analysis |
| B | DQN/PPO implementations and tuning, deep training for E1/E3/E4, Heuristic adapter, deep experiment artifacts and organisation |
| Both | Research design, protocol decisions, result interpretation and final documentation |

## References and acknowledgements

- Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed.
- [Gymnasium — Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/)

AI-assisted development and analysis were used during this project. The final report will document the specific AI use and the participants' verification of the work.
