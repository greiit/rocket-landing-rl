# Rocket Landing RL

Comparative study of classical and deep RL algorithms (Monte Carlo, SARSA, Q-learning, DQN, PPO + Random and Heuristic
baselines) for lunar-lander landing under wind disturbances (Gymnasium `LunarLander-v3`, discrete actions).
Full project plan: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).

## Status

| Part | Owner | State |
|---|---|---|
| Environment factory, wind presets, outcome criterion | A | done, unit-tested on a mock env; **verify on real Gymnasium** |
| State discretisation, Monte Carlo, SARSA, Q-learning, Random | A | done, unit-tested (hand-computed updates) |
| Tabular training pipeline (`train.py`), common evaluation (`evaluate.py`), CSV logs | A | done, tested end-to-end on a mock env |
| E1 / E2 / E3 scripts + figures | A (shared) | done on mock data; real runs not made yet |
| 2D demo (`visualization/simulation_2d.py`), calibration tools | A | done; rendering not run against the real renderer |
| Heuristic baseline, DQN, PPO, `train_deep`, E4, extra plots, app/3D | B | **not started** - see [`docs/HANDOFF_B.md`](docs/HANDOFF_B.md) |
| Report, video, AI-use statement | both | not started |

Tabular RL algorithms have been implemented and tested on the real LunarLander-v3 environment. Twelve main pilot experiments were completed to select the learning rate, epsilon decay schedule, and discretization bounds.

The preliminary hyperparameters have been selected. Detailed pilot results are available in [docs/TABULAR_TUNING.md](docs/TABULAR_TUNING.md).

The shared training budget is pending agreement between both participants. Main experiments (E1–E4) have not started yet.

## Install (Python 3.11, Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install swig
python -m pip install "gymnasium[box2d]" stable-baselines3 numpy pandas matplotlib pyyaml pytest
python -m pip check
python -m pip freeze > requirements-lock.txt     # commit it; the second machine installs the same versions
```

## First commands to run (in this order)

```powershell
python -m pytest                      # offline tests; the 3 "real_*" tests only run when Box2D is installed
python -m tools.verify_env            # checks the real LunarLander internals the outcome classifier relies on
python -m tools.calibrate_bins --episodes 50        # discretisation ranges: look at saturation, edit configs/default.yaml ONCE
python train.py --algo q_learning --pilot            # pilot: seed 31415, 50k steps, validation seeds 40000-40019
```

## Training, evaluation, experiments

```powershell
python train.py --algo q_learning --seed 42 --steps 50000 --bins 5 --wind none
python evaluate.py --algo q_learning --model models/q_learning__none__bins5__seed42__50k.npz --wind strong --episodes 100
python evaluate.py --algo random --wind moderate --episodes 100

python -m experiments.algorithm_comparison --algos monte_carlo sarsa q_learning --steps 1000000 --seeds 42 123 2026   # E1
python -m experiments.wind_robustness --steps 1000000                                                               # E3
python -m experiments.discretization_study --steps 1000000                                                          # E2
python -m experiments.robust_training --steps 1000000                                                               # E4 (needs deep RL)
python -m visualization.plots
python -m visualization.simulation_2d --algo q_learning --model models/<run_id>.npz --wind moderate --seed 10042
```

Everything is restartable: a finished run (`results/train/<run_id>/meta.json` with `status: complete`) and an already
evaluated `(run_id, eval_wind)` are skipped unless `--overwrite` is given. `--summarize-only` rebuilds tables/figures from
the CSV files, so results produced on two machines can be merged by copying `results/` and `models/` and summarising.

## Protocol (fixed in `configs/default.yaml`)

Training seeds 42/123/2026 · pilot seed 31415 · pilot eval seeds 40000-40019 · validation seeds 30000-30019 every ~50k steps ·
final test seeds 10000-10099 · training wind `none` for the MVP · one shared step budget for all algorithms. Tune only on
pilot/validation seeds. Learned agents are aggregated as mean ± SD (ddof=1) over training seeds; baselines report SD over test
episodes (marked `variability_source` in the CSVs).

## Outcome criterion

`environment/outcome.py` - mutually exclusive, priority `crash -> out_of_bounds -> success -> timeout -> other`.
`success` = terminated by coming to rest, both legs in contact, over the landing pad (`|x| <= 0.2`).
Reward >= 200 is **not** used as a success criterion.

## Layout

```
algorithms/   base.py, monte_carlo.py, sarsa.py, q_learning.py, tabular_trainer.py   (dqn.py, ppo.py, deep_trainer.py: B)
baselines/    random_agent.py                                                         (heuristic_agent.py: B)
environment/  lunar_lander.py (make_env), wind.py, discretization.py, outcome.py
experiments/  algorithm_comparison.py (E1), discretization_study.py (E2), wind_robustness.py (E3), robust_training.py (E4)
visualization/ plots.py, simulation_2d.py
utils/        rollout.py (shared episode loop), metrics.py, io.py, config.py, rng.py
tools/        verify_env.py, calibrate_bins.py
tests/        mock-environment tests (no Box2D needed)
```

Models (`models/*.npz`, `*.zip`) and per-run training logs are git-ignored; share them via the link: _TODO: add link_.

## Limitations (keep in the report)

Wind phase/magnitude is not observed (partial observability); discretisation loses information; tabular vs deep changes both the
algorithm and the state representation (E2 / a discretised DQN control are needed to separate the two); the MC return at the
time limit is a truncated return without bootstrap; wind units are simulator units, not m/s; equal seeds give comparable
conditions, not identical wind sequences across different policies.
