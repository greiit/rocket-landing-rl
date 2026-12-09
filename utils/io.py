"""Small I/O helpers: run ids, CSV logging, config/meta files, library versions."""
from __future__ import annotations

import csv
import json
import platform
import shutil
import time
from importlib import metadata
from pathlib import Path

import yaml

EPISODES_COLUMNS = [
    "run_id", "algorithm", "train_seed", "train_wind", "bins", "episode", "env_steps",
    "episode_return", "episode_length", "epsilon", "elapsed_seconds",
]
VALIDATION_COLUMNS = ["run_id", "env_steps", "eval_seed", "episode_return", "episode_length", "outcome"]
COVERAGE_COLUMNS = ["run_id", "env_steps", "visited_states", "visited_state_actions", "state_coverage", "state_action_coverage"]
EVAL_COLUMNS = [
    "run_id", "algorithm", "train_seed", "train_wind", "bins", "eval_wind", "eval_seed",
    "episode_return", "episode_length", "outcome", "main_engine_steps", "side_engine_steps",
    "final_x", "final_y", "final_angle",
]

TABULAR_ALGOS = ("monte_carlo", "sarsa", "q_learning")
DEEP_ALGOS = ("dqn", "ppo")
BASELINE_ALGOS = ("random", "heuristic")
LEARNING_ALGOS = TABULAR_ALGOS + DEEP_ALGOS
ALL_ALGOS = BASELINE_ALGOS + LEARNING_ALGOS


def budget_label(steps: int) -> str:
    if steps % 1_000_000 == 0:
        return f"{steps // 1_000_000}m"
    if steps % 1000 == 0:
        return f"{steps // 1000}k"
    return str(steps)


def make_run_id(algo: str, wind: str, seed: int, steps: int, bins: int | None = None, tag: str | None = None) -> str:
    """e.g. ``q_learning__none__bins5__seed42__1m`` (tabular) or ``ppo__none__seed42__1m`` (deep)."""
    parts = [algo, wind]
    if algo in TABULAR_ALGOS:
        parts.append(f"bins{bins}")
    parts += [f"seed{seed}", budget_label(steps)]
    if tag:
        parts.append(tag)
    return "__".join(parts)


class CSVLogger:
    """Append-only CSV writer with a fixed header."""

    def __init__(self, path, columns):
        self.path = Path(path)
        self.columns = list(columns)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=self.columns, extrasaction="raise")
        if new:
            self._w.writeheader()

    def write(self, row: dict):
        self._w.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in self.columns})

    def flush(self):
        self._fh.flush()

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def append_eval_rows(path, rows: list[dict], overwrite: bool = False) -> int:
    """Append evaluation rows, never silently duplicating ``(run_id, eval_wind)`` pairs.

    Returns the number of rows written. With ``overwrite=True`` the existing rows of the same
    ``(run_id, eval_wind)`` pairs are replaced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return 0
    keys = {(r["run_id"], r["eval_wind"]) for r in rows}
    existing = read_csv(path)
    clash = [r for r in existing if (r["run_id"], r["eval_wind"]) in keys]
    if clash and not overwrite:
        raise FileExistsError(
            f"{path} already has results for {sorted(keys)[:3]}...; pass overwrite=True / --overwrite to replace them"
        )
    kept = [r for r in existing if (r["run_id"], r["eval_wind"]) not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EVAL_COLUMNS)
        w.writeheader()
        for r in kept + rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in EVAL_COLUMNS})
    return len(rows)


def eval_done(path, run_id: str, eval_wind: str) -> bool:
    return any(r["run_id"] == run_id and r["eval_wind"] == eval_wind for r in read_csv(path))


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "matplotlib", "gymnasium", "box2d-py", "stable-baselines3", "torch", "PyYAML"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def hardware_info() -> dict:
    import os

    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def dump_yaml(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False, allow_unicode=True)


def load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def reset_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
