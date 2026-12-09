"""Training entry point (plan, section 8.2).

    python train.py --algo q_learning --seed 42 --steps 50000 --bins 5 --wind none
    python train.py --algo sarsa --pilot            # pilot protocol: seed 31415, 50k steps, eval seeds 40000-40019

Tabular methods (monte_carlo, sarsa, q_learning) are implemented here. DQN / PPO are Participant B's part
and are reached through ``algorithms.deep_trainer.train_deep`` (see docs/HANDOFF_B.md for the contract).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from algorithms import TABULAR_AGENTS
from algorithms.tabular_trainer import train_tabular
from environment.discretization import Discretizer
from environment.lunar_lander import make_env
from environment.wind import WIND_LEVELS
from utils.config import load_config, seed_range
from utils.io import (DEEP_ALGOS, LEARNING_ALGOS, dump_json, dump_yaml, hardware_info, library_versions,
                      load_json, make_run_id, now_iso, reset_dir)

ROOT = Path(__file__).resolve().parent


def run_status(run_id: str, root: Path = ROOT) -> str | None:
    meta = root / "results" / "train" / run_id / "meta.json"
    return load_json(meta).get("status") if meta.exists() else None


def train_run(algo: str, seed: int, steps: int, wind: str = "none", bins: int = 5, *, tag: str | None = None,
              env_factory=make_env, root: Path = ROOT, overwrite: bool = False, config: dict | None = None,
              checkpoint_interval: int | None = None, val_seeds=None, verbose: bool = True) -> dict:
    """Train one model and write model, config, train/validation logs and ``meta.json``.

    A finished run is skipped unless ``overwrite`` is set. Returns the run's ``meta`` dict.
    """
    if algo not in LEARNING_ALGOS:
        raise ValueError(f"unknown algorithm {algo!r}; expected one of {LEARNING_ALGOS}")
    cfg = config or load_config()
    proto = cfg["protocol"]
    checkpoint_interval = checkpoint_interval or proto["checkpoint_interval"]
    val_seeds = list(val_seeds) if val_seeds is not None else seed_range(proto["validation_seeds"])
    run_id = make_run_id(algo, wind, seed, steps, bins if algo not in DEEP_ALGOS else None, tag)
    run_dir = root / "results" / "train" / run_id
    model_path = root / "models" / f"{run_id}.npz"

    if run_status(run_id, root) == "complete" and not overwrite:
        if verbose:
            print(f"[{run_id}] already complete - skipping (use --overwrite to retrain)")
        return load_json(run_dir / "meta.json")
    if algo in DEEP_ALGOS:
        try:
            from algorithms.deep_trainer import train_deep  # Participant B
        except ImportError as e:
            raise NotImplementedError(
                "DQN/PPO training is Participant B's part: implement algorithms/deep_trainer.py::train_deep "
                "(contract in docs/HANDOFF_B.md)") from e
    reset_dir(run_dir)

    meta = {"run_id": run_id, "algorithm": algo, "train_seed": seed, "train_wind": wind,
            "bins": None if algo in DEEP_ALGOS else bins, "requested_steps": steps, "tag": tag,
            "checkpoint_interval": checkpoint_interval, "validation_seeds": [val_seeds[0], val_seeds[-1]],
            "status": "running", "started_at": now_iso(), "versions": library_versions(), "hardware": hardware_info()}

    if algo in DEEP_ALGOS:
        meta["status"] = "running"
        dump_json(meta, run_dir / "meta.json")
        dump_yaml({"algo": algo, "seed": seed, "steps": steps, "wind": wind, algo: cfg[algo]}, run_dir / "config.yaml")
        summary = train_deep(algo=algo, seed=seed, steps=steps, wind=wind, run_id=run_id, run_dir=run_dir,
                             model_path=model_path, config=cfg[algo], env_factory=env_factory,
                             checkpoint_interval=checkpoint_interval, val_seeds=val_seeds)
        best_q = None
    else:
        tab = cfg["tabular"]
        params = {**tab["common"], **tab[algo]}
        params["bins"] = bins
        disc = Discretizer(bins, tab["discretization"]["low"], tab["discretization"]["high"])
        agent = TABULAR_AGENTS[algo](bins=bins, alpha=params["alpha"], gamma=params["gamma"],
                                     epsilon_start=params["epsilon_start"], epsilon_final=params["epsilon_final"],
                                     decay_fraction=params["decay_fraction"], seed=seed, discretizer=disc)
        dump_json(meta, run_dir / "meta.json")
        dump_yaml({"algo": algo, "seed": seed, "steps": steps, "wind": wind, "params": params,
                   "discretization": disc.to_dict(), "protocol": {"checkpoint_interval": checkpoint_interval,
                                                                   "validation_seeds": [val_seeds[0], val_seeds[-1]]}},
                  run_dir / "config.yaml")
        summary = train_tabular(agent, env_factory, steps=steps, wind=wind, run_dir=run_dir, run_id=run_id,
                                algo_name=algo, seed=seed, checkpoint_interval=checkpoint_interval,
                                val_seeds=val_seeds, verbose=verbose)
        best_q = summary.pop("best_q")
        extra = {"run_id": run_id, "checkpoint": "final", "train_seed": seed, "train_wind": wind,
                 "actual_env_steps": summary["actual_env_steps"]}
        agent.save(model_path, extra=extra)
        if best_q is not None:
            agent.save(model_path.with_name(f"{run_id}_best.npz"), extra={**extra, "checkpoint": "best",
                                                                          "best_val_step": summary["best_val_step"]}, q=best_q)
        meta["model_path"] = str(model_path.relative_to(root))
        meta["best_model_path"] = str(model_path.with_name(f"{run_id}_best.npz").relative_to(root))
        meta["final_coverage"] = agent.coverage()

    meta.update(summary)
    meta.update(status="complete", finished_at=now_iso())
    dump_json(meta, run_dir / "meta.json")
    if verbose:
        print(f"[{run_id}] done: {meta['actual_env_steps']:,} steps in {meta['train_seconds']:.0f}s -> {meta.get('model_path')}")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=LEARNING_ALGOS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--bins", type=int, default=5, help="tabular methods only")
    ap.add_argument("--wind", default="none", choices=WIND_LEVELS)
    ap.add_argument("--pilot", action="store_true", help="pilot protocol (seed 31415, 50k steps, eval seeds 40000-40019, tag 'pilot')")
    ap.add_argument("--tag", default=None, help="suffix of the run id")
    ap.add_argument("--checkpoint-interval", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    proto = cfg["protocol"]
    seed, steps, tag, val_seeds = a.seed, a.steps, a.tag, None
    if a.pilot:
        seed = proto["pilot"]["seed"] if seed is None else seed
        steps = proto["pilot"]["steps"] if steps is None else steps
        tag = tag or "pilot"
        val_seeds = seed_range(proto["pilot"]["eval_seeds"])
    if seed is None or steps is None:
        ap.error("--seed and --steps are required (or use --pilot)")
    t = time.time()
    train_run(a.algo, seed, steps, a.wind, a.bins, tag=tag, overwrite=a.overwrite, config=cfg,
              checkpoint_interval=a.checkpoint_interval, val_seeds=val_seeds)
    print(f"total wall time {time.time() - t:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
