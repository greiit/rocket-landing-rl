"""Training loop shared by Monte Carlo, SARSA and Q-learning (plan, sections 6 and 8).

* epsilon decays linearly with *environment steps*;
* TD methods stop exactly at the step budget; Monte Carlo finishes its current episode (the
  overshoot is < 1000 steps and is logged as the actual number of steps);
* validation (greedy, separate env, fixed seeds) runs at the first opportunity after every
  ``checkpoint_interval`` steps; its wall-clock time is excluded from ``elapsed_seconds``;
* train reward (with exploration) and validation reward (greedy) are logged to different files.
"""
from __future__ import annotations

import copy
import time

from utils.io import COVERAGE_COLUMNS, EPISODES_COLUMNS, VALIDATION_COLUMNS, CSVLogger
from utils.rollout import run_episode

from .base import linear_epsilon


def train_tabular(agent, env_factory, *, steps: int, wind: str, run_dir, run_id: str, algo_name: str,
                  seed: int, checkpoint_interval: int = 50_000, val_seeds=range(30000, 30020),
                  verbose: bool = True) -> dict:
    from pathlib import Path

    run_dir = Path(run_dir)
    env = env_factory(wind=wind)
    val_env = env_factory(wind=wind)  # separate instance, same wind as in training
    eval_agent = copy.copy(agent)     # shares the live Q-table, has its own RNG
    val_seeds = list(val_seeds)

    ep_log = CSVLogger(run_dir / "episodes.csv", EPISODES_COLUMNS)
    val_log = CSVLogger(run_dir / "validation.csv", VALIDATION_COLUMNS)
    cov_log = CSVLogger(run_dir / "coverage.csv", COVERAGE_COLUMNS)

    def eps_at(n):
        return linear_epsilon(n, steps, agent.epsilon_start, agent.epsilon_final, agent.decay_fraction)

    state_box = {"val_time": 0.0, "next_ckpt": checkpoint_interval, "best": None, "best_q": None, "best_step": None, "last_val_step": -1}
    t0 = time.perf_counter()

    def validate(env_steps: int):
        tv = time.perf_counter()
        rets = []
        for s in val_seeds:
            rec = run_episode(eval_agent, val_env, s, deterministic=True)
            rets.append(rec["episode_return"])
            val_log.write({"run_id": run_id, "env_steps": env_steps, "eval_seed": s,
                           "episode_return": rec["episode_return"], "episode_length": rec["episode_length"],
                           "outcome": rec["outcome"]})
        cov_log.write({"run_id": run_id, "env_steps": env_steps, **agent.coverage()})
        mean_ret = sum(rets) / len(rets)
        if state_box["best"] is None or mean_ret > state_box["best"]:
            state_box.update(best=mean_ret, best_q=agent.q.copy(), best_step=env_steps)
        state_box["last_val_step"] = env_steps
        val_log.flush(); cov_log.flush()
        state_box["val_time"] += time.perf_counter() - tv
        while state_box["next_ckpt"] <= env_steps:
            state_box["next_ckpt"] += checkpoint_interval
        if verbose:
            print(f"[{run_id}] step {env_steps:>9,}  val mean return {mean_ret:8.1f}  eps {agent.epsilon:.2f}", flush=True)

    env_steps = episodes = 0
    first = True
    try:
        while env_steps < steps:
            obs, _ = env.reset(seed=seed) if first else env.reset()
            first = False
            agent.start_episode()
            state = agent.encode(obs)
            agent.epsilon = eps_at(env_steps)
            action = agent.epsilon_greedy(state)
            ep_return, ep_len, done, cut = 0.0, 0, False, False
            while True:
                obs, reward, terminated, truncated, _ = env.step(action)
                env_steps += 1
                ep_len += 1
                ep_return += float(reward)
                done = terminated or truncated
                next_state = agent.encode(obs)
                agent.epsilon = eps_at(env_steps)
                next_action = agent.epsilon_greedy(next_state)
                agent.observe(state, action, float(reward), next_state, next_action, bool(terminated))
                state, action = next_state, next_action
                if not agent.episode_based and env_steps >= state_box["next_ckpt"]:
                    validate(env_steps)
                if done:
                    break
                if not agent.episode_based and env_steps >= steps:
                    cut = True  # budget reached in the middle of an episode (TD only)
                    break
            agent.end_episode()
            if not cut:
                episodes += 1
                ep_log.write({"run_id": run_id, "algorithm": algo_name, "train_seed": seed, "train_wind": wind,
                              "bins": agent.bins, "episode": episodes, "env_steps": env_steps,
                              "episode_return": ep_return, "episode_length": ep_len,
                              "epsilon": round(agent.epsilon, 5),
                              "elapsed_seconds": round(time.perf_counter() - t0 - state_box["val_time"], 3)})
            if agent.episode_based and env_steps >= state_box["next_ckpt"]:
                validate(env_steps)
            if episodes % 200 == 0:
                ep_log.flush()
        if state_box["last_val_step"] != env_steps:
            validate(env_steps)  # final validation at the actual end of training
    finally:
        for lg in (ep_log, val_log, cov_log):
            lg.close()
        env.close(); val_env.close()

    total = time.perf_counter() - t0
    return {
        "actual_env_steps": env_steps, "episodes": episodes,
        "train_seconds": round(total - state_box["val_time"], 3),
        "validation_seconds": round(state_box["val_time"], 3),
        "best_val_return": state_box["best"], "best_val_step": state_box["best_step"],
        "best_q": state_box["best_q"],
    }
