"""E3 - Wind robustness (mandatory). Evaluate the E1 models (no retraining) at none/weak/moderate/strong.

    python -m experiments.wind_robustness --steps 1000000
    python -m experiments.wind_robustness --algos monte_carlo sarsa q_learning random heuristic

Same test seeds for every algorithm and wind level. Note: equal seeds give comparable *conditions*, not an identical
sequence of disturbances, because different actions lead to different trajectories.
Outputs: results/eval/e3_summary.csv, results/figures/wind_robustness.png, results/figures/wind_heatmap.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from environment.wind import WIND_LEVELS
from utils.io import ALL_ALGOS, BASELINE_ALGOS
from utils.metrics import aggregate_over_seeds, robustness_drop
from . import common as C


def summarize(root=C.ROOT, steps=None, train_wind="none", bins=5) -> "pd.DataFrame":
    runs = C.collect_runs(root)
    runs = runs[runs["train_wind"] == train_wind]
    if steps is not None:
        runs = runs[runs["requested_steps"] == steps]
    runs = runs[runs["bins"].isna() | (runs["bins"] == bins)]
    ev = C.load_eval(root)
    ev = ev[ev["run_id"].isin(set(runs["run_id"])) | ev["train_seed"].astype(str).eq("")]
    ev = ev[~ev["run_id"].str.endswith("__best")]
    per = C.model_level_table(ev, runs, root)
    per = robustness_drop(per, ["run_id"], metric="success_rate")
    per = robustness_drop(per, ["run_id"], metric="mean_return")
    metrics = ["mean_return", "success_rate", "crash_rate", "success_rate_drop", "mean_return_drop"]
    summary = aggregate_over_seeds(per, ["algorithm", "eval_wind"], metrics)
    wind_order = {w: i for i, w in enumerate(WIND_LEVELS)}
    algo_order = {a: i for i, a in enumerate(C.ALGO_LABELS)}
    summary = summary.sort_values(["algorithm", "eval_wind"], key=lambda s: s.map({**wind_order, **algo_order})).reset_index(drop=True)
    summary.to_csv(Path(root) / "results" / "eval" / "e3_summary.csv", index=False)
    per.to_csv(Path(root) / "results" / "eval" / "e3_per_model.csv", index=False)
    return summary


def main(argv=None):
    from utils.config import load_config
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=cfg["protocol"]["main_steps"])
    ap.add_argument("--algos", nargs="+", default=list(ALL_ALGOS), choices=ALL_ALGOS)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.summarize_only:
        runs = C.collect_runs()
        runs = runs[(runs["train_wind"] == "none") & (runs["requested_steps"] == a.steps) & runs["algorithm"].isin(a.algos)]
        for _, r in runs.iterrows():
            meta = {"algorithm": r["algorithm"], "model_path": r["model_path"]}
            C.ensure_evaluated(meta, WIND_LEVELS, episodes=a.episodes)
        C.ensure_baselines(WIND_LEVELS, episodes=a.episodes, which=[b for b in BASELINE_ALGOS if b in a.algos])
    s = summarize(steps=a.steps)
    print(s[["algorithm", "eval_wind", "n_models", "success_rate_mean", "success_rate_drop_mean", "mean_return_mean"]].to_string(index=False))
    from visualization import plots
    plots.make_e3_figures(C.ROOT)


if __name__ == "__main__":
    main()
