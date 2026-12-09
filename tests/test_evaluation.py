import numpy as np
import pandas as pd
import pytest

from algorithms.q_learning import QLearningAgent
from baselines.random_agent import RandomAgent
from environment.outcome import OUTCOMES, classify_outcome, helipad_range
from evaluate import evaluate_model
from tests.fakes import FakeLanderEnv, fake_factory
from utils.io import EVAL_COLUMNS, append_eval_rows, read_csv
from utils.metrics import (aggregate_over_seeds, episode_metrics, outcome_counts, per_run_table, robustness_drop,
                           steps_to_threshold)
from utils.rollout import evaluate_agent, run_episode


def _obs(x=0.0, l=1, r=1):
    return np.array([x, 0.0, 0, 0, 0, 0, l, r], dtype=np.float32)


def test_helipad_range_converted_to_normalised_x():
    lo, hi = helipad_range(FakeLanderEnv())
    assert (lo, hi) == pytest.approx((-0.2, 0.2))


def test_each_outcome_branch():
    e = FakeLanderEnv()
    assert classify_outcome(_obs(0.0, 0, 0), False, True, e) == "timeout"
    e.game_over = True
    assert classify_outcome(_obs(0.0, 1, 0), True, False, e) == "crash"
    e.game_over = False
    assert classify_outcome(_obs(1.2, 0, 0), True, False, e) == "out_of_bounds"
    assert classify_outcome(_obs(-1.0, 0, 0), True, False, e) == "out_of_bounds"
    e.lander.awake = False
    assert classify_outcome(_obs(0.1), True, False, e) == "success"
    assert classify_outcome(_obs(0.5), True, False, e) == "other"            # rest outside the pad
    assert classify_outcome(_obs(0.1, 1, 0), True, False, e) == "other"      # one leg only
    e.lander.awake = True
    assert classify_outcome(_obs(0.1), True, False, e) == "other"            # terminated but still awake


def test_priority_crash_over_out_of_bounds_and_terminal_over_timeout():
    e = FakeLanderEnv(); e.game_over = True
    assert classify_outcome(_obs(1.5), True, True, e) == "crash"
    e.game_over = False; e.lander.awake = False
    assert classify_outcome(_obs(0.0), True, True, e) == "success"           # terminated and truncated at once


def test_outcomes_sum_to_number_of_episodes():
    env = FakeLanderEnv()
    recs = evaluate_agent(RandomAgent(0), env, range(60))
    counts = outcome_counts(r["outcome"] for r in recs)
    assert sum(counts.values()) == 60 and set(counts) == set(OUTCOMES)


def test_run_episode_record_fields_and_engine_counts():
    env = FakeLanderEnv(max_steps=30)
    rec = run_episode(RandomAgent(1), env, 5, record_trajectory=True)
    assert rec["episode_length"] == len(rec["trajectory"])
    acts = [t["action"] for t in rec["trajectory"]]
    assert rec["main_engine_steps"] == acts.count(2) and rec["side_engine_steps"] == acts.count(1) + acts.count(3)
    assert rec["episode_return"] == pytest.approx(sum(t["reward"] for t in rec["trajectory"]))


def test_same_seed_same_result_for_every_agent_type():
    for agent in (RandomAgent(3), QLearningAgent(bins=3, seed=3)):
        a = run_episode(agent, FakeLanderEnv(), 10)
        b = run_episode(agent, FakeLanderEnv(), 10)
        assert a == b


def test_random_agent_is_random_but_controlled():
    r = RandomAgent(0); r.seed(1)
    a = [r.act(None) for _ in range(40)]
    r.seed(1); b = [r.act(None) for _ in range(40)]
    r.seed(2); c = [r.act(None) for _ in range(40)]
    assert a == b and a != c and set(a) == {0, 1, 2, 3}


def test_evaluate_model_writes_compatible_csv_and_skips_duplicates(tmp_path):
    out = tmp_path / "eval.csv"
    rows = evaluate_model("random", None, "none", range(10000, 10010), env_factory=fake_factory, out_path=out, verbose=False)
    assert len(rows) == 10
    got = read_csv(out)
    assert list(got[0]) == EVAL_COLUMNS and len(got) == 10
    assert evaluate_model("random", None, "none", range(10000, 10010), env_factory=fake_factory, out_path=out, verbose=False) == []
    evaluate_model("random", None, "weak", range(10000, 10010), env_factory=fake_factory, out_path=out, verbose=False)
    assert len(read_csv(out)) == 20
    with pytest.raises(FileExistsError):
        append_eval_rows(out, rows)
    append_eval_rows(out, rows, overwrite=True)
    assert len(read_csv(out)) == 20


def test_evaluate_trained_tabular_model(tmp_path):
    from train import train_run
    m = train_run("q_learning", 1, 1500, "none", 3, env_factory=fake_factory, root=tmp_path, checkpoint_interval=500,
                  val_seeds=range(2), verbose=False)
    out = tmp_path / "e.csv"
    rows = evaluate_model("q_learning", tmp_path / m["model_path"], "none", range(10000, 10005), env_factory=fake_factory,
                          out_path=out, verbose=False)
    assert rows[0]["run_id"] == m["run_id"] and rows[0]["train_seed"] == 1 and rows[0]["bins"] == 3
    rows_b = evaluate_model("q_learning", tmp_path / m["best_model_path"], "none", range(10000, 10005),
                            env_factory=fake_factory, out_path=out, verbose=False)
    assert rows_b[0]["run_id"] == m["run_id"] + "__best"


def test_metrics_aggregation_uses_seed_level_sd_ddof1():
    df = pd.DataFrame({"outcome": ["success"] * 8 + ["crash"] * 2, "episode_return": [200.0] * 8 + [-100.0] * 2,
                       "episode_length": [100] * 10, "main_engine_steps": [10] * 10, "side_engine_steps": [5] * 10})
    m = episode_metrics(df)
    assert m["success_rate"] == 80.0 and m["crash_rate"] == 20.0 and m["mean_return"] == pytest.approx(140.0)
    assert m["mean_length_success"] == 100
    per = pd.DataFrame({"algorithm": ["a"] * 3, "success_rate": [60.0, 70.0, 80.0], "mean_return": [1.0, 2.0, 3.0]})
    agg = aggregate_over_seeds(per, ["algorithm"], ["success_rate", "mean_return"])
    assert agg["success_rate_mean"][0] == 70.0 and agg["success_rate_sd"][0] == pytest.approx(10.0)
    assert agg["n_models"][0] == 3


def test_per_run_table_and_robustness_drop():
    rows = []
    for wind, succ in (("none", 8), ("strong", 3)):
        for i in range(10):
            rows.append({"run_id": "r", "algorithm": "a", "train_seed": 1, "train_wind": "none", "bins": 5, "eval_wind": wind,
                         "outcome": "success" if i < succ else "crash", "episode_return": 1.0, "episode_length": 10,
                         "main_engine_steps": 1, "side_engine_steps": 1})
    t = per_run_table(pd.DataFrame(rows))
    t = robustness_drop(t, ["run_id"])
    assert t.set_index("eval_wind")["success_rate_drop"].to_dict() == {"none": 0.0, "strong": 50.0}


def test_steps_to_threshold_not_reached_is_nan():
    v = pd.DataFrame({"env_steps": [100, 100, 200, 200], "episode_return": [0, 100, 250, 200]})
    assert steps_to_threshold(v) == 200
    assert np.isnan(steps_to_threshold(v, 500))
