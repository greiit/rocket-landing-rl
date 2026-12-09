"""E2 - State discretisation (extension). MC / SARSA / Q-learning with bins = 3, 5, 7, everything else fixed.

    python -m experiments.discretization_study --steps 1000000 --seeds 42 123 2026

bins=5 runs are reused from E1 automatically (same run id => skipped, not retrained).
Outputs: results/eval/e2_summary.csv, results/figures/discretization_study.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils.config import load_config
from utils.io import TABULAR_ALGOS
from . import common as C


def summarize(root=C.ROOT, steps=None) -> "pd.DataFrame":
    runs = C.collect_runs(root)
    runs = runs[runs["algorithm"].isin(TABULAR_ALGOS) & (runs["train_wind"] == "none")]
    if steps is not None:
        runs = runs[runs["requested_steps"] == steps]
    ev = C.load_eval(root)
    ev = ev[(ev["eval_wind"] == "none") & ev["run_id"].isin(set(runs["run_id"]))]
    per = C.model_level_table(ev, runs, root)
    per["bins"] = per["bins"].astype(int)
    summary = C.summarise_by_algorithm(per, by=("algorithm", "bins"),
                                       extra_metrics=("train_seconds", "final_state_action_coverage", "final_state_coverage"))
    summary = summary.sort_values(["algorithm", "bins"]).reset_index(drop=True)
    summary.to_csv(Path(root) / "results" / "eval" / "e2_summary.csv", index=False)
    return summary


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=cfg["protocol"]["main_steps"])
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg["protocol"]["training_seeds"])
    ap.add_argument("--algos", nargs="+", default=list(TABULAR_ALGOS), choices=TABULAR_ALGOS)
    ap.add_argument("--bins", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.summarize_only:
        for algo in a.algos:
            for b in a.bins:
                for seed in a.seeds:
                    meta = C.ensure_trained(algo, seed, a.steps, "none", b)
                    C.ensure_evaluated(meta, ["none"], episodes=a.episodes)
    s = summarize(steps=a.steps)
    print(s[["algorithm", "bins", "n_models", "mean_return_mean", "success_rate_mean", "final_state_action_coverage_mean"]].to_string(index=False))
    from visualization import plots
    plots.make_e2_figures(C.ROOT, steps=a.steps)


if __name__ == "__main__":
    main()
