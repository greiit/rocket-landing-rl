# Participant B — DQN

Copy the `algorithms/` and `tests/` folders into the existing rocket-landing-rl repository (merge folders, do not replace them). No shared files need editing. This patch implements DQN only, not PPO or the heuristic baseline.

From the repository root, activate your Python environment and install the existing requirements if needed (`python -m pip install -r requirements.txt`). For exact reproduction use the team's working locked environment.

## Tests and pilot

```bash
python -m pytest tests/test_dqn.py -q
python train.py --algo dqn --seed 42 --steps 2048 --tag smoke --checkpoint-interval 1024
python train.py --algo dqn --pilot
```

The 2,048-step smoke run tests integration, not learning: the configured replay warm-up is 10,000 steps. The 50,000-step pilot uses separate pilot seed 31415 and validation seeds 40000–40019. Inspect validation.csv, episodes.csv and sb3/progress.csv; do not choose parameters on the final test seeds.

## Main runs (after agreeing on the common budget with A)

```bash
python -m experiments.algorithm_comparison --algos dqn --steps 1000000 --seeds 42 123 2026 --episodes 100 --skip-baselines
```

If the whole team agrees to use 300,000 or 500,000 steps for all algorithms, change `--steps` accordingly. The existing experiment driver automatically evaluates on the fixed test seeds and produces the E1 figures. Pilot and smoke runs are not final results. If repeating evaluation with a different number of episodes, explicitly overwrite the existing evaluation records rather than silently reusing them.

## Wind evaluation

For each trained seed, run `evaluate.py` using its final model and each wind preset. Example:

```bash
python evaluate.py --algo dqn --model models/dqn__none__seed42__1m.zip --wind strong --episodes 100
```

Use `none`, `weak`, `moderate`, `strong` for all three final models. Best checkpoints are also saved, but primary comparisons use final models.

## Files

- `algorithms/dqn.py`: common Agent adapter for SB3 DQN.
- `algorithms/deep_trainer.py`: builds DQN from the YAML config, logs completed training episodes, validates on a separate environment after gradient updates, and saves final and best models plus sidecar metadata. The `.npz` path passed by the shared entry point is converted to `.zip` here.
- `tests/test_dqn.py`: integration test for training, save/load, CSV schema, final/best evaluation IDs using a tiny Gymnasium environment.

SB3 handles the replay buffer, target network, epsilon-greedy exploration and optimization. See https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html .

Validation: syntax checked; the pre-existing test suite passes for installed dependencies. Gymnasium, Box2D and SB3 are unavailable in the authoring workspace, so the new integration test is skipped here and actual training remains to be run on your machine. No results were generated or claimed.
