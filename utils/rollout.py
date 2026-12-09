"""Common evaluation core used by every agent (random, heuristic, tabular, DQN, PPO).

One function plays one episode and returns one record; ``evaluate_agent`` plays a list of seeds.
There is no algorithm-specific code here: an agent only has to provide ``act(obs, deterministic)``
and, optionally, ``seed(seed)`` (to make its own randomness reproducible per episode).
"""
from __future__ import annotations

from environment.outcome import classify_outcome

MAIN_ENGINE_ACTION = 2
SIDE_ENGINE_ACTIONS = (1, 3)


def run_episode(agent, env, seed: int, deterministic: bool = True, record_trajectory: bool = False) -> dict:
    """Play one episode starting with ``env.reset(seed=seed)``.

    Returns a dict with ``episode_return``, ``episode_length``, ``outcome``, engine usage and the final
    ``x, y, angle``; with ``record_trajectory=True`` also a ``trajectory`` list
    (``step, x, y, vx, vy, angle, action, reward``).
    """
    if hasattr(agent, "seed"):
        agent.seed(seed)
    obs, _ = env.reset(seed=seed)
    total, steps, main, side = 0.0, 0, 0, 0
    terminated = truncated = False
    traj = []
    while not (terminated or truncated):
        action = int(agent.act(obs, deterministic=deterministic))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        if record_trajectory:
            traj.append(
                {"step": steps, "x": float(obs[0]), "y": float(obs[1]), "vx": float(obs[2]), "vy": float(obs[3]),
                 "angle": float(obs[4]), "action": action, "reward": float(reward)}
            )
        obs = next_obs
        total += float(reward)
        steps += 1
        main += action == MAIN_ENGINE_ACTION
        side += action in SIDE_ENGINE_ACTIONS
    rec = {
        "eval_seed": int(seed),
        "episode_return": total,
        "episode_length": steps,
        "outcome": classify_outcome(obs, terminated, truncated, env),
        "main_engine_steps": int(main),
        "side_engine_steps": int(side),
        "final_x": float(obs[0]),
        "final_y": float(obs[1]),
        "final_angle": float(obs[4]),
    }
    if record_trajectory:
        rec["trajectory"] = traj
    return rec


def evaluate_agent(agent, env, seeds, deterministic: bool = True) -> list[dict]:
    """Same ``env`` instance for all seeds (each episode starts with ``reset(seed=...)``)."""
    return [run_episode(agent, env, s, deterministic=deterministic) for s in seeds]
