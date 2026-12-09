"""Metrics and aggregation (plan, section 10).

Aggregation order: first metrics per trained model (over its test episodes), then mean and
SD (ddof=1) across independent training seeds. Success rate is aggregated as a share per seed,
never by pooling all episodes as if they were independent trainings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from environment.outcome import OUTCOMES

SUCCESS_THRESHOLD_RETURN = 200.0


def outcome_counts(outcomes) -> dict:
    outcomes = list(outcomes)
    unknown = set(outcomes) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"unknown outcomes: {unknown}")
    counts = {o: 0 for o in OUTCOMES}
    for o in outcomes:
        counts[o] += 1
    assert sum(counts.values()) == len(outcomes)
    return counts


def episode_metrics(df: pd.DataFrame) -> dict:
    """Metrics of one model (or one baseline) from its episode-level rows."""
    n = len(df)
    if n == 0:
        raise ValueError("no episodes")
    counts = outcome_counts(df["outcome"])
    ok = df["outcome"] == "success"
    return {
        "n_episodes": n,
        "mean_return": float(df["episode_return"].mean()),
        "std_return_episodes": float(df["episode_return"].std(ddof=1)) if n > 1 else float("nan"),
        "success_rate": 100.0 * counts["success"] / n,
        "crash_rate": 100.0 * counts["crash"] / n,
        "out_of_bounds_rate": 100.0 * counts["out_of_bounds"] / n,
        "timeout_rate": 100.0 * counts["timeout"] / n,
        "other_rate": 100.0 * counts["other"] / n,
        "mean_length": float(df["episode_length"].mean()),
        "mean_length_success": float(df.loc[ok, "episode_length"].mean()) if ok.any() else float("nan"),
        "main_engine_steps": float(df["main_engine_steps"].mean()),
        "side_engine_steps": float(df["side_engine_steps"].mean()),
    }


def per_run_table(eval_df: pd.DataFrame, group_cols=("run_id", "algorithm", "train_seed", "train_wind", "bins", "eval_wind")) -> pd.DataFrame:
    """One row of ``episode_metrics`` per (model, eval wind)."""
    df = eval_df.copy()
    for c in group_cols:
        if c not in df:
            df[c] = ""
    df[list(group_cols)] = df[list(group_cols)].fillna("")
    rows = []
    for key, g in df.groupby(list(group_cols), sort=False, dropna=False):
        rows.append({**dict(zip(group_cols, key)), **episode_metrics(g)})
    return pd.DataFrame(rows)


def aggregate_over_seeds(per_run: pd.DataFrame, by, metrics) -> pd.DataFrame:
    """mean / SD(ddof=1) / n of ``metrics`` across the models of each group (e.g. training seeds)."""
    by = list(by)
    metrics = list(metrics)
    res = per_run.groupby(by, sort=False, dropna=False)
    frames = []
    for m in metrics:
        frames.append(res[m].mean().rename(f"{m}_mean"))
        frames.append(res[m].std(ddof=1).rename(f"{m}_sd"))
    n = res[metrics[0]].count().rename("n_models")
    return pd.concat(frames + [n], axis=1).reset_index()


def steps_to_threshold(validation: pd.DataFrame, threshold: float = SUCCESS_THRESHOLD_RETURN) -> float:
    """First checkpoint (env steps) whose mean validation return reaches ``threshold``; NaN = not reached."""
    if validation.empty:
        return float("nan")
    cp = validation.groupby("env_steps")["episode_return"].mean().sort_index()
    hit = cp[cp >= threshold]
    return float(hit.index[0]) if len(hit) else float("nan")


def robustness_drop(table: pd.DataFrame, id_cols, wind_col="eval_wind", metric="success_rate", reference="none") -> pd.DataFrame:
    """Adds ``<metric>_drop`` = metric(reference wind) - metric(wind), in the metric's units (percentage points for success)."""
    t = table.copy()
    ref = t[t[wind_col] == reference].set_index(list(id_cols))[metric].rename("_ref")
    t = t.join(ref, on=list(id_cols))
    t[f"{metric}_drop"] = t["_ref"] - t[metric]
    return t.drop(columns="_ref")
