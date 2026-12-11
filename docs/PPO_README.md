# Participant B — PPO

Apply this patch to the existing rocket-landing-rl project root. Add algorithms/ppo.py and tests/test_ppo.py; replace algorithms/deep_trainer.py. Do not replace your configs or delete existing DQN results. The shared trainer supports both DQN and PPO.

## Run from your project root (Mac terminal)

```bash
python3 -m pytest tests/test_dqn.py tests/test_ppo.py -q
python3 train.py --algo ppo --seed 42 --steps 2048 --tag smoke --checkpoint-interval 1024
python3 train.py --algo ppo --pilot
python3 -m experiments.algorithm_comparison --algos ppo --steps 1000000 --seeds 42 123 2026 --episodes 100 --skip-baselines
python3 -m experiments.wind_robustness --algos ppo --steps 1000000 --episodes 100
```

Review pilot validation before starting the main runs. The E1/E3 scripts evaluate final checkpoints in the common results/eval/episodes.csv. They regenerate shared summaries and plots, including other available algorithms. The following evaluates validation-selected PPO checkpoints separately (none, weak, moderate, strong):

```bash
for seed in 42 123 2026; do
    for wind in none weak moderate strong; do
        python3 evaluate.py --algo ppo --model models/ppo__none__seed${seed}__1m_best.zip --wind $wind --episodes 100 --out results/eval/ppo_best.csv
    done
done
```

Do not select checkpoints using test scores. Compare final with final for the official comparison, and validation-selected with validation-selected for the separate DQN/PPO comparison; existing test results are exploratory if used to decide protocol, so use fresh held-out seeds for confirmatory evaluation.

## Implementation notes
- Existing configs/default.yaml is unchanged. PPO uses its existing section, including n_steps=1024, batch_size=64, n_epochs=10, gamma=0.99, ent_coef=0.01, learning_rate=0.0003, clip_range=0.2, gae_lambda=0.95 and two 64-unit layers in each actor/critic MLP (SB3 defaults for other parameters).
- PPO samples from a categorical policy during training, not epsilon-greedy; its epsilon column is empty. Evaluation uses deterministic actions. SB3 progress.csv records policy/value losses, entropy loss, approximate KL and clip fraction. The final update is flushed explicitly; its row can share a timestep with the previous logged row.
- PPO finishes complete rollouts. With one environment and n_steps=1024, the requested 1,000,000 steps become 1,000,448. The 50k pilot becomes 50,176. Validation runs after completed rollouts/updates when the interval is reached, and at training end. Log actual steps; the requested budget remains common.
- Existing DQN configuration, checkpoints and evaluation files are not changed by the patch. No retraining of DQN is required.
- New PPO test exercises training, rollout overshoot, save/load, CSV and final/best evaluation. Syntax was checked and the existing dependency-free tests passed. Gymnasium and SB3 were unavailable here, so deep integration tests were skipped and real PPO training has not been executed. Run the tests on your Mac before training.
