# Handoff to Participant B (Deep RL)

Everything B needs from A already exists and is tested. B only has to add the files below; the shared pipeline
(`train.py`, `evaluate.py`, `experiments/*`, `visualization/plots.py`) picks them up automatically.

## Contracts

1. **Agent interface** (`algorithms/base.py::Agent`): `act(obs, deterministic=True) -> int`, `save(path)`, optional `seed(seed)`.
2. **`algorithms/dqn.py::DQNAgent`, `algorithms/ppo.py::PPOAgent`** - adapters around SB3 models with
   `act` (`model.predict(obs, deterministic=...)`), `save(path)` and `@classmethod load(path) -> Agent`. Models are `models/<run_id>.zip`;
   next to it write `models/<run_id>.json` = `{"extra": {"run_id": ..., "train_seed": ..., "train_wind": ...}}` so that
   `evaluate.py` can fill the CSV columns.
3. **`algorithms/deep_trainer.py::train_deep(*, algo, seed, steps, wind, run_id, run_dir, model_path, config, env_factory,
   checkpoint_interval, val_seeds) -> dict`**. It must write `run_dir/episodes.csv` and `run_dir/validation.csv`
   (columns in `utils/io.py`: `EPISODES_COLUMNS`, `VALIDATION_COLUMNS`), save the model to `model_path`, and return a dict with at least
   `actual_env_steps`, `episodes`, `train_seconds`, `validation_seconds`, `best_val_return`, `best_val_step` and also `model_path`
   and `best_model_path` (paths relative to the repo root, as strings). Validation must use `utils.rollout.run_episode`
   on a separate env with the training wind. `train.py` already handles run ids, skipping, `config.yaml`, `meta.json`, seeds,
   `--pilot`. Use `Monitor`, `device="cpu"`, `policy_kwargs=dict(net_arch=[64, 64])`; log the *actual* number of steps (PPO overshoots).
4. **`baselines/heuristic_agent.py::HeuristicAgent()`** - wrap `gymnasium.envs.box2d.lunar_lander.heuristic(env, obs)`; needs the env, so create
   it lazily in `act`/constructor. Mention source and licence in the report.
5. `python -m tools.verify_env` includes a check "heuristic lands successfully in most episodes" - it is the sanity test of the outcome classifier.

## What already works for B

- `make_env(wind)`, wind presets, outcome classifier, `utils.rollout.run_episode / evaluate_agent`, CSV formats and aggregation
  (`utils/metrics.py`), E1/E3/E4 summaries and figures (`visualization/plots.py`; extend with trajectory examples).
- `python -m experiments.algorithm_comparison --algos dqn ppo ...` and `python -m experiments.robust_training` will run the moment
  `train_deep` exists.
- Tests to add: model save/load round trip and evaluation of a loaded DQN/PPO (`tests/test_evaluation.py` has the tabular versions).

## Not done by A (B's list in the plan)
Heuristic baseline, DQN/PPO, validation callbacks for SB3, E4 run, extra figures (trajectory examples), optional `app.py`, 3D.
