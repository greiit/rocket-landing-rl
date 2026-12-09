"""Shared helpers of the experiment scripts: train-if-missing, evaluate-if-missing, collect results, summarise."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from environment.lunar_lander import make_env
from environment.wind import WIND_LEVELS
from evaluate import evaluate_model
from train import train_run
from utils.config import load_config, seed_range
from utils.io import DEEP_ALGOS, TABULAR_ALGOS, load_json, make_run_id, read_csv
from utils.metrics import aggregate_over_seeds, per_run_table, steps_to_threshold

ROOT = Path(__file__).resolve().parent.parent
EVAL_CSV = "results/eval/episodes.csv"

ALGO_LABELS = {"random": "Random", "heuristic": "Heuristic", "monte_carlo": "Monte Carlo", "sarsa": "SARSA",
               "q_learning": "Q-learning", "dqn": "DQN", "ppo": "PPO"}
SUMMARY_METRICS = ["mean_return", "success_rate", "crash_rate", "out_of_bounds_rate", "timeout_rate", "other_rate",
                   "mean_length", "main_engine_steps", "side_engine_steps"]


def get_test_seeds(cfg=None, n=None):
    s = seed_range((cfg or load_config())["protocol"]["test_seeds"])
    return s[:n] if n else s


def ensure_trained(algo, seed, steps, wind="none", bins=5, *, root=ROOT, env_factory=make_env, overwrite=False,
                   tag=None, **kw) -> dict:
    return train_run(algo, seed, steps, wind, bins, root=Path(root), env_factory=env_factory, overwrite=overwrite, tag=tag, **kw)


def ensure_evaluated(meta: dict, winds, *, root=ROOT, env_factory=make_env, episodes=100, overwrite=False, checkpoint="final"):
    root = Path(root)
    key = "model_path" if checkpoint == "final" else "best_model_path"
    model = root / meta[key]
    for w in winds:
        evaluate_model(meta["algorithm"], model, w, get_test_seeds(n=episodes), env_factory=env_factory,
                       out_path=root / EVAL_CSV, overwrite=overwrite)


def ensure_baselines(winds, *, root=ROOT, env_factory=make_env, episodes=100, which=("random", "heuristic")):
    root = Path(root)
    for algo in which:
        for w in winds:
            try:
                evaluate_model(algo, None, w, get_test_seeds(n=episodes), env_factory=env_factory, out_path=root / EVAL_CSV)
            except ImportError as e:  # heuristic = Participant B's file
                print(f"[warn] baseline {algo} skipped: {e}")
                break


def collect_runs(root=ROOT) -> pd.DataFrame:
    """All finished training runs (``results/train/*/meta.json``)."""
    rows = []
    for p in sorted((Path(root) / "results" / "train").glob("*/meta.json")):
        m = load_json(p)
        if m.get("status") == "complete":
            rows.append({k: m.get(k) for k in ("run_id", "algorithm", "train_seed", "train_wind", "bins", "requested_steps",
                                               "actual_env_steps", "train_seconds", "validation_seconds", "tag",
                                               "checkpoint_interval", "best_val_return", "best_val_step", "model_path", "best_model_path")}
                        | {"final_state_action_coverage": (m.get("final_coverage") or {}).get("state_action_coverage"),
                           "final_state_coverage": (m.get("final_coverage") or {}).get("state_coverage")})
    return pd.DataFrame(rows)


def load_eval(root=ROOT) -> pd.DataFrame:
    df = pd.DataFrame(read_csv(Path(root) / EVAL_CSV))
    if df.empty:
        return df
    for c in ("episode_return", "episode_length", "main_engine_steps", "side_engine_steps", "final_x", "final_y", "final_angle"):
        df[c] = pd.to_numeric(df[c])
    return df


def load_validation(run_ids, root=ROOT) -> pd.DataFrame:
    frames = []
    for rid in run_ids:
        rows = read_csv(Path(root) / "results" / "train" / rid / "validation.csv")
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame(columns=["run_id", "env_steps", "eval_seed", "episode_return", "episode_length", "outcome"])
    df = pd.concat(frames)
    df["env_steps"] = pd.to_numeric(df["env_steps"]); df["episode_return"] = pd.to_numeric(df["episode_return"])
    return df


def sample_efficiency(runs: pd.DataFrame, root=ROOT, threshold=200.0) -> pd.DataFrame:
    """Per run: first validation checkpoint with mean return >= threshold (NaN = not reached; never replaced by 0)."""
    out = []
    for _, r in runs.iterrows():
        v = load_validation([r["run_id"]], root)
        out.append({"run_id": r["run_id"], "steps_to_threshold": steps_to_threshold(v, threshold)})
    return pd.DataFrame(out)


def model_level_table(eval_df: pd.DataFrame, runs: pd.DataFrame, root=ROOT) -> pd.DataFrame:
    """One row per (trained model, eval wind) with metrics + training time + sample efficiency (+ coverage)."""
    per = per_run_table(eval_df)
    if runs.empty:
        return per
    se = sample_efficiency(runs, root)
    extra = runs[["run_id", "train_seconds", "final_state_action_coverage", "final_state_coverage"]].merge(se, on="run_id")
    return per.merge(extra, on="run_id", how="left")


def summarise_by_algorithm(per: pd.DataFrame, by=("algorithm",), extra_metrics=("train_seconds",)) -> pd.DataFrame:
    """mean/SD(ddof=1) over training seeds for learned agents; baselines get SD over test episodes (flagged)."""
    by = list(by)
    metrics = SUMMARY_METRICS + [m for m in extra_metrics if m in per]
    learned = per[per["train_seed"].astype(str) != ""]
    base = per[per["train_seed"].astype(str) == ""]
    parts = []
    if not learned.empty:
        agg = aggregate_over_seeds(learned, by, metrics)
        if "steps_to_threshold" in learned:
            g = learned.groupby(by, sort=False)["steps_to_threshold"]
            agg = agg.merge(pd.DataFrame({"n_reached_threshold": g.count(), "steps_to_threshold_mean": g.mean()}).reset_index(), on=by)
        agg["variability_source"] = "training_seeds"
        parts.append(agg)
    if not base.empty:
        b = aggregate_over_seeds(base, by, metrics)
        # baselines have one "model": the SD that matters is over test episodes
        for _, row in base.iterrows():
            b.loc[(b[by] == row[by].values).all(axis=1), "mean_return_sd"] = row["std_return_episodes"]
        b["variability_source"] = "test_episodes"
        parts.append(b)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
