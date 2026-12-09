"""End-to-end test of E1/E2/E3 + figures on the Gymnasium-free mock environment."""
import numpy as np
import pandas as pd

from environment.wind import WIND_LEVELS
from experiments import algorithm_comparison as E1
from experiments import common as C
from experiments import discretization_study as E2
from experiments import wind_robustness as E3
from tests.fakes import fake_factory
from visualization import plots

STEPS = 1500


def _run_all(root, algos=("monte_carlo", "sarsa", "q_learning"), bins=(3,), seeds=(1, 2)):
    for algo in algos:
        for b in bins:
            for s in seeds:
                meta = C.ensure_trained(algo, s, STEPS, "none", b, root=root, env_factory=fake_factory,
                                        checkpoint_interval=500, val_seeds=range(3), verbose=False)
                C.ensure_evaluated(meta, WIND_LEVELS, root=root, env_factory=fake_factory, episodes=8)
    C.ensure_baselines(WIND_LEVELS, root=root, env_factory=fake_factory, episodes=8, which=("random",))


def test_e1_e3_summaries_and_figures(tmp_path):
    _run_all(tmp_path, bins=(5,))
    s = E1.summarize(tmp_path, steps=STEPS)
    assert set(s["algorithm"]) == {"monte_carlo", "sarsa", "q_learning", "random"}
    row = s[s["algorithm"] == "sarsa"].iloc[0]
    assert row["n_models"] == 2 and row["variability_source"] == "training_seeds"
    assert s[s["algorithm"] == "random"].iloc[0]["variability_source"] == "test_episodes"
    # outcome rates of every algorithm sum to 100 %
    rates = s[["success_rate_mean", "crash_rate_mean", "out_of_bounds_rate_mean", "timeout_rate_mean", "other_rate_mean"]].sum(axis=1)
    assert np.allclose(rates, 100.0)
    figs = plots.make_e1_figures(tmp_path, steps=STEPS)
    assert len(figs) == 2 and all(f.exists() and f.stat().st_size > 5000 for f in figs)

    s3 = E3.summarize(tmp_path, steps=STEPS)
    assert set(s3["eval_wind"]) == set(WIND_LEVELS)
    none = s3[s3["eval_wind"] == "none"]
    assert np.allclose(none["success_rate_drop_mean"], 0.0)
    figs = plots.make_e3_figures(tmp_path)
    assert len(figs) == 2 and all(f.exists() for f in figs)


def test_e2_summary_reuses_bins5_and_plots(tmp_path):
    _run_all(tmp_path, bins=(3, 5))
    s = E2.summarize(tmp_path, steps=STEPS)
    assert sorted(s["bins"].unique()) == [3, 5] and set(s["algorithm"]) == {"monte_carlo", "sarsa", "q_learning"}
    assert (s["final_state_action_coverage_mean"] > 0).all() and (s["n_models"] == 2).all()
    assert plots.make_e2_figures(tmp_path)[0].exists()


def test_e1_before_and_after_a_second_machine_adds_results(tmp_path):
    """Participant B's results can simply be copied into results/ and --summarize-only picks them up."""
    _run_all(tmp_path, algos=("q_learning",), bins=(5,))
    first = E1.summarize(tmp_path, steps=STEPS)
    _run_all(tmp_path, algos=("sarsa",), bins=(5,))      # q_learning runs/evals are skipped, not duplicated
    second = E1.summarize(tmp_path, steps=STEPS)
    assert len(second) == len(first) + 1
    ev = C.load_eval(tmp_path)
    assert not ev.duplicated(["run_id", "eval_wind", "eval_seed"]).any()


def test_learning_curve_alignment(tmp_path):
    _run_all(tmp_path, algos=("q_learning",), bins=(3,))
    runs = C.collect_runs(tmp_path)
    t = plots.learning_curve_table(C.load_validation(runs["run_id"], tmp_path), runs, 500)
    assert set(t["step_bucket"]) == {500, 1000, 1500}
