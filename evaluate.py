"""Common evaluation entry point (plan, sections 5 and 8.2).

    python evaluate.py --algo q_learning --model models/q_learning__none__bins5__seed42__1m.npz --wind strong --episodes 100
    python evaluate.py --algo random --wind moderate --episodes 100

Every agent is evaluated by the same ``utils.rollout`` code on test seeds 10000.. (greedy / deterministic;
Random stays random). Results are appended to ``results/eval/episodes.csv`` (never duplicated silently).

Loader contract for Participant B (see docs/HANDOFF_B.md):
    algorithms.dqn.DQNAgent.load(path) and algorithms.ppo.PPOAgent.load(path) -> Agent
    baselines.heuristic_agent.HeuristicAgent() -> Agent
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from environment.lunar_lander import make_env
from environment.wind import WIND_LEVELS
from utils.config import load_config, seed_range
from utils.io import ALL_ALGOS, DEEP_ALGOS, append_eval_rows, eval_done, load_json
from utils.rollout import evaluate_agent

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "eval" / "episodes.csv"


def load_agent(algo: str, model_path=None, seed: int = 0):
    """Returns ``(agent, info)`` where ``info`` holds the run metadata for the CSV."""
    info = {"run_id": f"{algo}__eval", "train_seed": "", "train_wind": "", "bins": ""}
    if algo == "random":
        from baselines.random_agent import RandomAgent
        return RandomAgent(seed), info
    if algo == "heuristic":
        from baselines.heuristic_agent import HeuristicAgent  # Participant B
        return HeuristicAgent(), info
    if model_path is None:
        raise ValueError(f"--model is required for {algo}")
    model_path = Path(model_path)
    if algo in DEEP_ALGOS:
        mod = __import__(f"algorithms.{algo}", fromlist=["x"])  # Participant B
        cls = getattr(mod, "DQNAgent" if algo == "dqn" else "PPOAgent")
        agent = cls.load(model_path)
        meta = load_json(model_path.with_suffix(".json")) if model_path.with_suffix(".json").exists() else {}
        extra = meta.get("extra", {})
        info.update(run_id=extra.get("run_id", model_path.stem), train_seed=extra.get("train_seed", ""),
                    train_wind=extra.get("train_wind", ""))
        return agent, info
    from algorithms import TABULAR_AGENTS
    agent = TABULAR_AGENTS[algo].load(model_path)
    extra = agent.loaded_meta.get("extra", {})
    rid = extra.get("run_id", model_path.stem)
    if extra.get("checkpoint") == "best":
        rid += "__best"
    info.update(run_id=rid, train_seed=extra.get("train_seed", agent.seed_value),
                train_wind=extra.get("train_wind", ""), bins=agent.bins)
    return agent, info


def evaluate_model(algo: str, model_path, wind: str, seeds, *, env_factory=make_env, out_path=DEFAULT_OUT,
                   overwrite: bool = False, seed: int = 0, verbose: bool = True) -> list[dict]:
    """Evaluate one model at one wind level and append the episode rows to ``out_path``."""
    agent, info = load_agent(algo, model_path, seed=seed)
    if not overwrite and eval_done(out_path, info["run_id"], wind):
        if verbose:
            print(f"[{info['run_id']}] wind={wind}: already evaluated - skipping")
        return []
    env = env_factory(wind=wind)
    try:
        recs = evaluate_agent(agent, env, seeds, deterministic=True)
    finally:
        env.close()
    rows = [{**info, "algorithm": algo, "eval_wind": wind, **{k: v for k, v in r.items() if k != "trajectory"}} for r in recs]
    append_eval_rows(out_path, rows, overwrite=overwrite)
    if verbose:
        n = len(rows)
        succ = sum(r["outcome"] == "success" for r in rows)
        mean = sum(r["episode_return"] for r in rows) / n
        print(f"[{info['run_id']}] wind={wind}: {n} episodes, mean return {mean:.1f}, success {100 * succ / n:.0f}%")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=ALL_ALGOS)
    ap.add_argument("--model", default=None)
    ap.add_argument("--wind", default="none", choices=WIND_LEVELS)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=None, help="first test seed (default: protocol test seeds, 10000)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    start = a.seed_start if a.seed_start is not None else seed_range(load_config()["protocol"]["test_seeds"])[0]
    evaluate_model(a.algo, a.model, a.wind, range(start, start + a.episodes), out_path=a.out, overwrite=a.overwrite)


if __name__ == "__main__":
    sys.exit(main())
