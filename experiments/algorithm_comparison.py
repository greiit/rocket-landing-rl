"""E1 - Algorithm comparison (mandatory). Train every learner without wind, evaluate on the test seeds, add baselines.

    python -m experiments.algorithm_comparison --steps 1000000 --seeds 42 123 2026
    python -m experiments.algorithm_comparison --algos monte_carlo sarsa q_learning ...   # Participant A's machine
    python -m experiments.algorithm_comparison --algos dqn ppo ...                        # Participant B's machine
    python -m experiments.algorithm_comparison --summarize-only                           # after merging both machines' results

Outputs: results/eval/e1_summary.csv, results/figures/learning_curves.png, results/figures/algorithm_comparison.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils.config import load_config
from utils.io import LEARNING_ALGOS, make_run_id
from . import common as C


def summarize(root=C.ROOT, steps=None, wind="none", bins=5) -> "pd.DataFrame":
    runs = C.collect_runs(root)
    ev = C.load_eval(root)
    if ev.empty:
        raise SystemExit("no evaluation results yet")
    ev = ev[(ev["eval_wind"] == "none")]
    if steps is not None and not runs.empty:
        runs = runs[(runs["requested_steps"] == steps) & (runs["train_wind"] == wind)]
        runs = runs[(runs["bins"].isna()) | (runs["bins"] == bins)]
        ev = ev[ev["run_id"].isin(set(runs["run_id"])) | ev["train_seed"].astype(str).eq("")]
    ev = ev[~ev["run_id"].str.endswith("__best")]
    per = C.model_level_table(ev, runs, root)
    summary = C.summarise_by_algorithm(per)
    order = {a: i for i, a in enumerate(C.ALGO_LABELS)}
    summary = summary.sort_values("algorithm", key=lambda s: s.map(order)).reset_index(drop=True)
    out = Path(root) / "results" / "eval" / "e1_summary.csv"
    summary.to_csv(out, index=False)
    per.to_csv(Path(root) / "results" / "eval" / "e1_per_model.csv", index=False)
    return summary


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=cfg["protocol"]["main_steps"])
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg["protocol"]["training_seeds"])
    ap.add_argument("--algos", nargs="+", default=list(LEARNING_ALGOS), choices=LEARNING_ALGOS)
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    if not a.summarize_only:
        for algo in a.algos:
            for seed in a.seeds:
                meta = C.ensure_trained(algo, seed, a.steps, "none", a.bins, overwrite=a.overwrite)
                C.ensure_evaluated(meta, ["none"], episodes=a.episodes)
        if not a.skip_baselines:
            C.ensure_baselines(["none"], episodes=a.episodes)
    summary = summarize(steps=a.steps, bins=a.bins)
    print(summary[["algorithm", "n_models", "mean_return_mean", "mean_return_sd", "success_rate_mean", "success_rate_sd"]].to_string(index=False))
    from visualization import plots
    plots.make_e1_figures(C.ROOT, steps=a.steps)


if __name__ == "__main__":
    main()
