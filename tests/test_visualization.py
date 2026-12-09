import numpy as np

from algorithms.q_learning import QLearningAgent
from baselines.random_agent import RandomAgent
from tests.fakes import fake_factory
from tools.calibrate_bins import collect_observations
from utils.io import read_csv
from visualization import simulation_2d as S


def test_single_and_side_by_side_episodes_are_independent(tmp_path):
    a = S.Episode("Q-learning", QLearningAgent(bins=3, seed=1), "none", 10042, env_factory=fake_factory)
    b = S.Episode("Random", RandomAgent(0), "none", 10042, env_factory=fake_factory)
    assert a.env is not b.env
    frames = S.run([a, b], window=False)
    assert a.done and b.done and a.outcome and b.outcome
    assert frames[0].shape[1] == 2 * a.last_frame.shape[1] and frames[0].dtype == np.uint8
    # a finished episode keeps its last frame while the other one continues; both used the same initial seed
    assert a.traj[0]["x"] == b.traj[0]["x"]

    gif, csv_path = tmp_path / "d.gif", tmp_path / "t.csv"
    S.save_gif(frames, gif); S.save_trajectory(a.traj, csv_path)
    assert gif.stat().st_size > 0
    rows = read_csv(csv_path)
    assert len(rows) == a.t and list(rows[0]) == ["step", "x", "y", "vx", "vy", "angle", "action", "reward"]


def test_calibration_collects_observations():
    obs = collect_observations(RandomAgent(0), fake_factory, 3)
    assert obs.ndim == 2 and obs.shape[1] == 8 and len(obs) > 3
