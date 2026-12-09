"""Calibrate the discretisation ranges ONCE, before the main experiments (plan, section 6.1).

    python -m tools.calibrate_bins --episodes 50                      # random policy
    python -m tools.calibrate_bins --algo q_learning --model models/<pilot run>.npz --episodes 50

Prints, per continuous observation component, how many observations saturate the current ``low/high`` and the 1/50/99
percentiles. If a range saturates a lot, edit ``tabular.discretization`` in configs/default.yaml, then FREEZE it for
every tabular run (E2 changes only the number of bins).
"""
from __future__ import annotations

import argparse

import numpy as np

from environment.discretization import CONTINUOUS_NAMES, observation_stats
from environment.lunar_lander import make_env
from utils.config import load_config
from utils.io import dump_json


def collect_observations(agent, env_factory, episodes, wind="none", seed0=40000, deterministic=False):
    env = env_factory(wind=wind)
    obs_all = []
    for ep in range(episodes):
        if hasattr(agent, "seed"):
            agent.seed(seed0 + ep)
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        while not done:
            obs_all.append(np.asarray(obs, dtype=np.float64))
            obs, _, term, trunc, _ = env.step(int(agent.act(obs, deterministic=deterministic)))
            done = term or trunc
    env.close()
    return np.array(obs_all)


def main(argv=None):
    from evaluate import load_agent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="random"); ap.add_argument("--model"); ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--wind", default="none"); ap.add_argument("--out", default="results/pilot_observation_stats.json")
    a = ap.parse_args(argv)
    cfg = load_config()["tabular"]["discretization"]
    agent, _ = load_agent(a.algo, a.model)
    obs = collect_observations(agent, make_env, a.episodes, a.wind)
    stats = observation_stats(obs, cfg["low"], cfg["high"])
    print(f"{len(obs)} observations from {a.episodes} episodes")
    print(f"{'component':18s} {'range':>14s} {'<low %':>8s} {'>high %':>8s} {'p1':>7s} {'p50':>7s} {'p99':>7s}")
    for i, n in enumerate(CONTINUOUS_NAMES):
        s = stats[n]
        print(f"{n:18s} [{cfg['low'][i]:5.1f},{cfg['high'][i]:5.1f}] {100*s['below_low']:8.2f} {100*s['above_high']:8.2f} {s['p1']:7.2f} {s['p50']:7.2f} {s['p99']:7.2f}")
    dump_json(stats, a.out)


if __name__ == "__main__":
    main()
