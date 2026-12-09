"""FIRST thing to run on a machine with Gymnasium + Box2D installed:  python -m tools.verify_env

Checks everything that the offline unit tests could not: the installed LunarLander really exposes the internals
used by the outcome classifier, wind presets are accepted, seeds are reproducible and the classifier produces
sensible outcomes for scripted behaviours.
"""
from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import gymnasium as gym
    from baselines.random_agent import RandomAgent
    from environment.lunar_lander import ENV_ID, make_env
    from environment.outcome import OUTCOMES, helipad_range
    from environment.wind import WIND_LEVELS
    from utils.io import library_versions
    from utils.rollout import run_episode

    print("versions:", library_versions())
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

    env = make_env("none")
    obs, _ = env.reset(seed=42)
    u = env.unwrapped
    check("observation shape (8,) / 4 discrete actions", obs.shape == (8,) and env.action_space.n == 4)
    check("env id and time limit", env.spec.id == ENV_ID and env.spec.max_episode_steps == 1000, str(env.spec.max_episode_steps))
    check("internal attributes game_over / lander.awake / helipad_x1", hasattr(u, "game_over") and hasattr(u.lander, "awake") and hasattr(u, "helipad_x1"))
    check("helipad is x in [-0.2, 0.2]", np.allclose(helipad_range(env), (-0.2, 0.2), atol=1e-6), str(helipad_range(env)))
    check("gravity -10", abs(u.world.gravity[1] + 10.0) < 1e-9, str(u.world.gravity))
    a, b = make_env("none"), make_env("none")
    check("same seed -> same initial observation", np.array_equal(a.reset(seed=7)[0], b.reset(seed=7)[0]))

    for w in WIND_LEVELS:
        e = make_env(w)
        wp = (e.unwrapped.wind_power, e.unwrapped.turbulence_power, e.unwrapped.enable_wind)
        recs = [run_episode(RandomAgent(0), e, s) for s in range(20)]
        check(f"wind={w}: params {wp}, 20 random episodes finish", all(r["outcome"] in OUTCOMES and r["episode_length"] <= 1000 for r in recs),
              "outcomes " + str({o: sum(r["outcome"] == o for r in recs) for o in OUTCOMES}))

    # scripted behaviour must produce at least a crash/other outcome, and heuristic (if present) should often succeed
    try:
        from baselines.heuristic_agent import HeuristicAgent
        e = make_env("none")
        recs = [run_episode(HeuristicAgent(), e, 10000 + s) for s in range(30)]
        succ = sum(r["outcome"] == "success" for r in recs)
        check("heuristic lands successfully in most episodes (classifier sanity)", succ >= 15, f"{succ}/30 success")
    except ImportError:
        print("SKIP heuristic sanity check (baselines/heuristic_agent.py not written yet)")

    # wind should change the dynamics: an agent doing nothing drifts differently
    class Noop:
        def act(self, o, deterministic=True): return 0
    xs = []
    for w in ("none", "strong"):
        e = make_env(w); xs.append(run_episode(Noop(), e, 3)["final_x"])
    check("strong wind changes the trajectory of a no-op agent", xs[0] != xs[1], str(xs))
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED - read the FAIL lines before training anything")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
