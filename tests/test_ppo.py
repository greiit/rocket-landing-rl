"""PPO integration tests with a small real Gymnasium environment (no Box2D)."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from algorithms.ppo import PPOAgent
from evaluate import evaluate_model
from train import train_run
from utils.config import load_config
from utils.io import read_csv, EPISODES_COLUMNS, VALIDATION_COLUMNS


class TinyLander(gym.Env):
    observation_space = gym.spaces.Box(-2, 2, shape=(8,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        obs = np.zeros(8, dtype=np.float32)
        obs[1] = self.steps/10
        return obs, float(action == 2), self.steps >= 5, False, {}


def factory(wind="none"):
    return TinyLander()


def test_ppo_train_save_evaluate(tmp_path):
    cfg = load_config()
    cfg["ppo"].update(n_steps=16, batch_size=8, n_epochs=2, net_arch=[8, 8])
    meta = train_run("ppo", 42, 30, root=tmp_path, env_factory=factory,
                     config=cfg, checkpoint_interval=16, val_seeds=[30000, 30001], verbose=False)
    assert meta["requested_steps"] == 30
    assert meta["actual_env_steps"] == 32  # PPO completes the last rollout
    assert meta["episodes"] == 6
    assert meta["best_val_step"] in (16, 32)
    assert meta["model_path"].endswith(".zip")
    final = tmp_path / meta["model_path"]
    best = tmp_path / meta["best_model_path"]
    assert final.exists() and best.exists()
    agent = PPOAgent.load(final)
    obs = np.zeros(8, dtype=np.float32)
    action = agent.act(obs)
    assert 0 <= action < 4
    agent.save(tmp_path / "roundtrip.zip")
    assert PPOAgent.load(tmp_path / "roundtrip.zip").act(obs) == action
    run_dir = tmp_path / "results" / "train" / meta["run_id"]
    eps = read_csv(run_dir / "episodes.csv")
    vals = read_csv(run_dir / "validation.csv")
    assert list(eps[0]) == EPISODES_COLUMNS
    assert list(vals[0]) == VALIDATION_COLUMNS
    assert all(row["algorithm"] == "ppo" and row["epsilon"] == "" for row in eps)
    assert (run_dir / "sb3" / "progress.csv").exists()
    assert {int(v["env_steps"]) for v in vals} == {16, 32}
    assert len(vals) == 4
    out = tmp_path / "eval.csv"
    rows = evaluate_model("ppo", final, "none", [10000, 10001], env_factory=factory, out_path=out, verbose=False)
    assert rows[0]["train_seed"] == 42 and rows[0]["run_id"] == meta["run_id"]
    rows = evaluate_model("ppo", best, "none", [10000], env_factory=factory, out_path=out, verbose=False)
    assert rows[0]["run_id"] == meta["run_id"] + "__best"
