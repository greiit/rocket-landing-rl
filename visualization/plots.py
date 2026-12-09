"""Figures built only from the real CSV files (never from assumed results).

    python -m visualization.plots            # all figures that the available results allow

Participant B can extend this file (trajectory examples, E4 styling, ...); the E1/E2/E3 figures used by the
experiment scripts are implemented here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.outcome import OUTCOMES
from environment.wind import WIND_LEVELS

LABELS = {"random": "Random", "heuristic": "Heuristic", "monte_carlo": "Monte Carlo", "sarsa": "SARSA",
          "q_learning": "Q-learning", "dqn": "DQN", "ppo": "PPO"}
COLORS = {"random": "#9e9e9e", "heuristic": "#616161", "monte_carlo": "#1f77b4", "sarsa": "#2ca02c",
          "q_learning": "#ff7f0e", "dqn": "#d62728", "ppo": "#9467bd"}
OUTCOME_COLORS = {"success": "#2ca02c", "crash": "#d62728", "out_of_bounds": "#ff7f0e", "timeout": "#1f77b4", "other": "#9e9e9e"}


def _fig_dir(root):
    d = Path(root) / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lab(a):
    return LABELS.get(a, a)


# ------------------------------------------------------------------------------------------------ learning curves
def learning_curve_table(validation: pd.DataFrame, runs: pd.DataFrame, interval: int) -> pd.DataFrame:
    """mean validation return per (run, checkpoint bucket); the bucket is the checkpoint step rounded to ``interval``."""
    v = validation.copy()
    v["step_bucket"] = (np.round(v["env_steps"] / interval) * interval).astype(int)
    per_run = v.groupby(["run_id", "step_bucket"])["episode_return"].mean().rename("val_return").reset_index()
    return per_run.merge(runs[["run_id", "algorithm"]], on="run_id")


def plot_learning_curves(root, runs, baselines: dict | None = None, out=None, interval: int | None = None):
    from experiments.common import load_validation
    if runs.empty:
        return None
    interval = interval or int(runs["checkpoint_interval"].dropna().iloc[0])
    table = learning_curve_table(load_validation(runs["run_id"], root), runs, interval)
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, g in table.groupby("algorithm", sort=False):
        piv = g.pivot(index="step_bucket", columns="run_id", values="val_return").sort_index()
        m = piv.mean(axis=1)
        ax.plot(m.index, m.values, label=f"{_lab(algo)} (n={piv.shape[1]})", color=COLORS.get(algo))
        if piv.shape[1] > 1:
            sd = piv.std(axis=1, ddof=1)
            ax.fill_between(m.index, m - sd, m + sd, alpha=0.2, color=COLORS.get(algo))
    for name, val in (baselines or {}).items():
        ax.axhline(val, ls="--", color=COLORS.get(name), label=f"{_lab(name)} (test mean)")
    ax.set_xlabel("environment steps"); ax.set_ylabel("mean validation return (greedy)")
    ax.set_title("Learning curves: mean ± 1 SD over training seeds"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    out = out or _fig_dir(root) / "learning_curves.png"
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------------ E1 comparison
def plot_algorithm_comparison(root, summary: pd.DataFrame, out=None):
    s = summary.copy()
    x = np.arange(len(s)); names = [_lab(a) for a in s["algorithm"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    ax.bar(x, s["mean_return_mean"], yerr=s["mean_return_sd"].fillna(0), capsize=4,
           color=[COLORS.get(a) for a in s["algorithm"]])
    ax.set_xticks(x, names, rotation=30, ha="right"); ax.set_ylabel("mean test return"); ax.set_title("Mean test return (± SD)")
    ax.axhline(0, color="k", lw=0.5)
    ax = axes[1]
    ax.bar(x, s["success_rate_mean"], yerr=s["success_rate_sd"].fillna(0), capsize=4, color=[COLORS.get(a) for a in s["algorithm"]])
    ax.set_xticks(x, names, rotation=30, ha="right"); ax.set_ylabel("success rate, %"); ax.set_ylim(0, 100); ax.set_title("Success rate (± SD)")
    ax = axes[2]
    bottom = np.zeros(len(s))
    for o in OUTCOMES:
        col = {"success": "success_rate_mean", "crash": "crash_rate_mean", "out_of_bounds": "out_of_bounds_rate_mean",
               "timeout": "timeout_rate_mean", "other": "other_rate_mean"}[o]
        ax.bar(x, s[col].fillna(0), bottom=bottom, label=o, color=OUTCOME_COLORS[o]); bottom += s[col].fillna(0).values
    ax.set_xticks(x, names, rotation=30, ha="right"); ax.set_ylabel("% of test episodes"); ax.set_title("Outcome distribution"); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=5)
    note = "Learned agents: SD over training seeds. Random/Heuristic: SD over test episodes (no training seeds)."
    fig.text(0.5, 0.005, note, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = out or _fig_dir(root) / "algorithm_comparison.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def make_e1_figures(root, steps=None):
    from experiments import common as C
    runs = C.collect_runs(root)
    if steps is not None and not runs.empty:
        runs = runs[(runs["requested_steps"] == steps) & (runs["train_wind"] == "none")]
        runs = runs[runs["bins"].isna() | (runs["bins"] == 5)]
    out = []
    summ_path = Path(root) / "results" / "eval" / "e1_summary.csv"
    if summ_path.exists():
        summary = pd.read_csv(summ_path)
        base = {r["algorithm"]: r["mean_return_mean"] for _, r in summary.iterrows() if r["variability_source"] == "test_episodes"}
        out.append(plot_learning_curves(root, runs, base))
        out.append(plot_algorithm_comparison(root, summary))
    return [o for o in out if o]


# ------------------------------------------------------------------------------------------------ E2
def plot_discretization(root, summary: pd.DataFrame, out=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [("mean_return", "mean test return"), ("success_rate", "success rate, %"),
              ("final_state_action_coverage", "state-action coverage")]
    for ax, (m, yl) in zip(axes, panels):
        for algo, g in summary.groupby("algorithm", sort=False):
            g = g.sort_values("bins")
            ax.errorbar(g["bins"], g[f"{m}_mean"], yerr=g[f"{m}_sd"].fillna(0), marker="o", capsize=3, label=_lab(algo), color=COLORS.get(algo))
        ax.set_xlabel("bins per continuous dimension"); ax.set_ylabel(yl); ax.set_xticks(sorted(summary["bins"].unique())); ax.grid(alpha=0.3)
        if m == "final_state_action_coverage":
            ax.set_yscale("log")
    axes[0].legend(); fig.suptitle("E2: effect of the number of discretisation intervals (mean ± SD over training seeds)")
    fig.tight_layout(); out = out or _fig_dir(root) / "discretization_study.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def make_e2_figures(root, steps=None):
    p = Path(root) / "results" / "eval" / "e2_summary.csv"
    return [plot_discretization(root, pd.read_csv(p))] if p.exists() else []


# ------------------------------------------------------------------------------------------------ E3
def plot_wind_robustness(root, summary: pd.DataFrame, out=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(WIND_LEVELS))
    for ax, (m, yl) in zip(axes, [("success_rate", "success rate, %"), ("mean_return", "mean test return")]):
        for algo, g in summary.groupby("algorithm", sort=False):
            g = g.set_index("eval_wind").reindex(WIND_LEVELS)
            ax.errorbar(x, g[f"{m}_mean"], yerr=g[f"{m}_sd"].fillna(0), marker="o", capsize=3, label=_lab(algo), color=COLORS.get(algo))
        ax.set_xticks(x, WIND_LEVELS); ax.set_xlabel("wind level at test time (models trained without wind)"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    axes[0].set_ylim(0, 100); axes[0].legend(fontsize=8)
    fig.tight_layout(); out = out or _fig_dir(root) / "wind_robustness.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def plot_wind_heatmap(root, summary: pd.DataFrame, out=None):
    piv = summary.pivot(index="algorithm", columns="eval_wind", values="success_rate_mean")[list(WIND_LEVELS)]
    piv = piv.reindex([a for a in LABELS if a in piv.index])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(piv.values, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns); ax.set_yticks(range(len(piv.index)), [_lab(a) for a in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, "" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, label="success rate, %"); ax.set_title("Success rate by algorithm and wind")
    fig.tight_layout(); out = out or _fig_dir(root) / "wind_heatmap.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def make_e3_figures(root):
    p = Path(root) / "results" / "eval" / "e3_summary.csv"
    if not p.exists():
        return []
    s = pd.read_csv(p)
    return [plot_wind_robustness(root, s), plot_wind_heatmap(root, s)]


# ------------------------------------------------------------------------------------------------ E4
def plot_robust_training(root, summary: pd.DataFrame, out=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(WIND_LEVELS))
    for ax, (m, yl) in zip(axes, [("success_rate", "success rate, %"), ("mean_return", "mean test return")]):
        for (algo, tw), g in summary.groupby(["algorithm", "train_wind"], sort=False):
            g = g.set_index("eval_wind").reindex(WIND_LEVELS)
            ax.errorbar(x, g[f"{m}_mean"], yerr=g[f"{m}_sd"].fillna(0), marker="o", capsize=3, ls="-" if tw == "none" else "--",
                        label=f"{_lab(algo)}, trained: {tw}", color=COLORS.get(algo))
        ax.set_xticks(x, WIND_LEVELS); ax.set_xlabel("wind level at test time"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); out = out or _fig_dir(root) / "robust_training.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def make_e4_figures(root):
    p = Path(root) / "results" / "eval" / "e4_summary.csv"
    return [plot_robust_training(root, pd.read_csv(p))] if p.exists() else []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args(argv)
    made = make_e1_figures(a.root) + make_e2_figures(a.root) + make_e3_figures(a.root) + make_e4_figures(a.root)
    print("\n".join(str(m) for m in made) or "no summaries found - run the experiment scripts first")


if __name__ == "__main__":
    main()
