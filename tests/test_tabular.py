import numpy as np
import pytest

from algorithms import TABULAR_AGENTS, load_tabular
from algorithms.base import linear_epsilon
from algorithms.monte_carlo import MonteCarloAgent
from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent
from tests.fakes import bandit_factory, fake_factory
from train import run_status, train_run
from utils.config import load_config
from utils.io import read_csv

S0, S1 = (0,) * 8, (1,) * 8


def test_qlearning_update_by_hand():
    a = QLearningAgent(bins=3, alpha=0.5, gamma=0.9)
    a.q[S1] = [1.0, 4.0, 2.0, 0.0]
    a.observe(S0, 2, 1.0, S1, 0, terminated=False)
    assert a.q[S0 + (2,)] == pytest.approx(0.5 * (1.0 + 0.9 * 4.0))
    a.observe(S0, 1, 2.0, S1, 0, terminated=True)   # terminal: target = r only
    assert a.q[S0 + (1,)] == pytest.approx(0.5 * 2.0)
    assert a.visits[S0 + (2,)] == 1


def test_sarsa_uses_executed_next_action_not_max():
    a = SarsaAgent(bins=3, alpha=0.5, gamma=0.9)
    a.q[S1] = [1.0, 4.0, 2.0, 0.0]
    a.observe(S0, 0, 1.0, S1, 2, terminated=False)  # a' = 2 -> Q = 2, not max = 4
    assert a.q[S0 + (0,)] == pytest.approx(0.5 * (1.0 + 0.9 * 2.0))
    a.observe(S0, 3, 3.0, S1, 1, terminated=True)
    assert a.q[S0 + (3,)] == pytest.approx(1.5)


def test_truncation_keeps_bootstrap_termination_does_not():
    for cls in (QLearningAgent, SarsaAgent):
        a = cls(bins=3, alpha=1.0, gamma=0.5)
        a.q[S1] = [2.0, 2.0, 2.0, 2.0]
        a.observe(S0, 0, 1.0, S1, 0, terminated=False)  # truncated episode -> terminated=False
        assert a.q[S0 + (0,)] == pytest.approx(2.0)
        a.observe(S0, 1, 1.0, S1, 0, terminated=True)
        assert a.q[S0 + (1,)] == pytest.approx(1.0)


def test_monte_carlo_every_visit_returns():
    a = MonteCarloAgent(bins=3, alpha=1.0, gamma=0.5)
    a.start_episode()
    for r, s in zip([1.0, 2.0, 3.0], [S0, S1, S0]):
        a.observe(s, 0, r, None, None, False)
    first_return = a.end_episode()
    # G2 = 3, G1 = 2 + 1.5 = 3.5, G0 = 1 + 1.75 = 2.75; S0 is visited twice (t=0, t=2): every-visit updates both
    assert first_return == pytest.approx(2.75)
    assert a.q[S1 + (0,)] == pytest.approx(3.5)
    assert a.visits[S0 + (0,)] == 2
    # applied backwards: first Q[S0]=3 (t=2), then Q[S0] += 1.0*(2.75-3) -> 2.75
    assert a.q[S0 + (0,)] == pytest.approx(2.75)


def test_monte_carlo_constant_alpha():
    a = MonteCarloAgent(bins=3, alpha=0.05, gamma=1.0)
    a.start_episode(); a.observe(S0, 1, 10.0, None, None, True); a.end_episode()
    assert a.q[S0 + (1,)] == pytest.approx(0.5)


def test_epsilon_schedule():
    f = lambda n: linear_epsilon(n, 1000, 1.0, 0.05, 0.8)
    assert f(0) == 1.0 and f(800) == pytest.approx(0.05) and f(1000) == pytest.approx(0.05)
    assert f(400) == pytest.approx(0.525)


def test_tie_breaking_random_but_reproducible():
    picks = []
    for _ in range(2):
        a = QLearningAgent(bins=3, seed=7)
        picks.append([a.greedy_action(S0) for _ in range(30)])
    assert picks[0] == picks[1] and len(set(picks[0])) > 1
    a = QLearningAgent(bins=3); a.q[S0] = [0, 0, 5, 5]
    assert {a.greedy_action(S0) for _ in range(50)} == {2, 3}
    a.q[S0] = [0, 9, 5, 5]
    assert {a.greedy_action(S0) for _ in range(20)} == {1}


def test_seed_hook_makes_eval_reproducible():
    a = QLearningAgent(bins=3, seed=1)
    obs = np.zeros(8)
    a.seed(5); x = [a.act(obs) for _ in range(20)]
    a.seed(5); y = [a.act(obs) for _ in range(20)]
    assert x == y


@pytest.mark.parametrize("algo", sorted(TABULAR_AGENTS))
def test_save_load_roundtrip(tmp_path, algo):
    a = TABULAR_AGENTS[algo](bins=3, seed=3)
    a.q[S0 + (2,)] = 1.5; a.visits[S0 + (2,)] = 4
    p = a.save(tmp_path / "m", extra={"run_id": "r"})
    b = load_tabular(p)
    assert type(b) is type(a) and b.bins == 3 and b.seed_value == 3
    assert b.q[S0 + (2,)] == 1.5 and b.visits[S0 + (2,)] == 4 and b.q.dtype == np.float32
    assert b.loaded_meta["extra"]["run_id"] == "r"
    with pytest.raises(ValueError):
        {"q_learning": SarsaAgent, "sarsa": QLearningAgent, "monte_carlo": SarsaAgent}[algo].load(p)


def test_unvisited_extreme_observation_does_not_crash_act():
    a = QLearningAgent(bins=5)
    assert a.act(np.array([9, -9, 9, -9, 9, -9, 1, 1], dtype=np.float32)) in range(4)


def _cfg(tmp_path):
    return load_config()


@pytest.mark.parametrize("algo", sorted(TABULAR_AGENTS))
def test_every_method_learns_the_bandit(tmp_path, algo):
    meta = train_run(algo, 1, 3000, "none", 3, env_factory=bandit_factory, root=tmp_path, checkpoint_interval=1000,
                     val_seeds=range(5), verbose=False)
    a = load_tabular(tmp_path / meta["model_path"])
    assert a.act(np.zeros(8)) == 2
    rows = read_csv(tmp_path / "results/train" / meta["run_id"] / "validation.csv")
    assert float(rows[-1]["episode_return"]) == 5.0


def test_budget_exact_for_td_and_small_overshoot_for_mc(tmp_path):
    for algo in ("q_learning", "sarsa"):
        m = train_run(algo, 1, 1234, "none", 3, env_factory=fake_factory, root=tmp_path, checkpoint_interval=500,
                      val_seeds=range(2), verbose=False)
        assert m["actual_env_steps"] == 1234
    m = train_run("monte_carlo", 1, 1234, "none", 3, env_factory=fake_factory, root=tmp_path, checkpoint_interval=500,
                  val_seeds=range(2), verbose=False)
    assert 1234 <= m["actual_env_steps"] < 1234 + 200


def test_run_outputs_and_skip_and_overwrite(tmp_path):
    m = train_run("q_learning", 42, 2000, "none", 3, env_factory=fake_factory, root=tmp_path, checkpoint_interval=1000,
                  val_seeds=range(3), verbose=False)
    assert m["run_id"] == "q_learning__none__bins3__seed42__2k"
    d = tmp_path / "results/train" / m["run_id"]
    for f in ("episodes.csv", "validation.csv", "coverage.csv", "config.yaml", "meta.json"):
        assert (d / f).exists()
    assert (tmp_path / "models" / f"{m['run_id']}.npz").exists() and (tmp_path / "models" / f"{m['run_id']}_best.json").exists()
    eps = read_csv(d / "episodes.csv")
    assert list(eps[0]) == ["run_id", "algorithm", "train_seed", "train_wind", "bins", "episode", "env_steps",
                            "episode_return", "episode_length", "epsilon", "elapsed_seconds"]
    steps = [int(r["env_steps"]) for r in read_csv(d / "validation.csv")]
    assert sorted(set(steps)) == [1000, 2000]
    assert run_status(m["run_id"], tmp_path) == "complete"
    mtime = (d / "meta.json").stat().st_mtime_ns
    train_run("q_learning", 42, 2000, "none", 3, env_factory=fake_factory, root=tmp_path, verbose=False)
    assert (d / "meta.json").stat().st_mtime_ns == mtime           # skipped
    train_run("q_learning", 42, 2000, "none", 3, env_factory=fake_factory, root=tmp_path, checkpoint_interval=1000,
              val_seeds=range(3), overwrite=True, verbose=False)
    assert (d / "meta.json").stat().st_mtime_ns != mtime


def test_training_is_reproducible(tmp_path):
    qs = []
    for i in range(2):
        m = train_run("sarsa", 5, 1500, "none", 3, env_factory=fake_factory, root=tmp_path / str(i),
                      checkpoint_interval=500, val_seeds=range(2), verbose=False)
        qs.append(np.load(tmp_path / str(i) / m["model_path"])["q"])
    assert np.array_equal(qs[0], qs[1])


def test_deep_algos_report_handoff(tmp_path):
    with pytest.raises(NotImplementedError):
        train_run("dqn", 1, 1000, "none", env_factory=fake_factory, root=tmp_path, verbose=False)


def test_coverage_counts():
    a = QLearningAgent(bins=3)
    a.observe(S0, 0, 0.0, S1, 0, False); a.observe(S0, 1, 0.0, S1, 0, False)
    c = a.coverage()
    assert c["visited_states"] == 1 and c["visited_state_actions"] == 2
    assert c["state_action_coverage"] == pytest.approx(2 / 11664)
