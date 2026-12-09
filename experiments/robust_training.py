"""E4 - Robust training (extension, first priority after the MVP; Participant B's experiment).

Train DQN and PPO with the ``moderate`` wind (same budget, architecture, seeds and hyper-parameters as E1), evaluate
at the four wind levels and compare with the ``train_wind=none`` models of E1.

    python -m experiments.robust_training --steps 1000000 --seeds 42 123 2026

Outputs: results/eval/e4_summary.csv, results/figures/robust_training.png
Needs Participant B's deep-RL training (algorithms/deep_trainer.py); with ``--algos q_learning sarsa monte_carlo`` it
also works for the tabular methods.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from environment.wind import WIND_LEVELS
from utils.config import load_config
from utils.io import LEARNING_ALGOS
from utils.metrics import aggregate_over_seeds
from . import common as C


def summarize(root=C.ROOT, steps=None, algos=("dqn", "ppo"), bins=5) -> "pd.DataFrame":
    runs = C.collect_runs(root)
    runs = runs[runs["algorithm"].isin(algos)]
    if steps is not None:
        runs = runs[runs["requested_steps"] == steps]
    runs = runs[runs["bins"].isna() | (runs["bins"] == bins)]
    ev = C.load_eval(root)
    ev = ev[ev["run_id"].isin(set(runs["run_id"]))]
    per = C.model_level_table(ev, runs, root)
    summary = aggregate_over_seeds(per, ["algorithm", "train_wind", "eval_wind"], ["mean_return", "success_rate", "crash_rate"])
    summary.to_csv(Path(root) / "results" / "eval" / "e4_summary.csv", index=False)
    return summary


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=cfg["protocol"]["main_steps"])
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg["protocol"]["training_seeds"])
    ap.add_argument("--algos", nargs="+", default=["dqn", "ppo"], choices=LEARNING_ALGOS)
    ap.add_argument("--train-wind", default="moderate", choices=WIND_LEVELS)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.summarize_only:
        for algo in a.algos:
            for seed in a.seeds:
                meta_none = C.ensure_trained(algo, seed, a.steps, "none")
                C.ensure_evaluated(meta_none, WIND_LEVELS, episodes=a.episodes)
                meta_w = C.ensure_trained(algo, seed, a.steps, a.train_wind)
                C.ensure_evaluated(meta_w, WIND_LEVELS, episodes=a.episodes)
    s = summarize(steps=a.steps, algos=a.algos)
    print(s.to_string(index=False))
    from visualization import plots
    plots.make_e4_figures(C.ROOT)


if __name__ == "__main__":
    main()
