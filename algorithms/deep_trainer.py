"""DQN and PPO training, validation and logging for the shared pipeline."""
import time
from pathlib import Path

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from algorithms.dqn import DQNAgent
from algorithms.ppo import PPOAgent
from utils.io import CSVLogger, EPISODES_COLUMNS, VALIDATION_COLUMNS, dump_json
from utils.rollout import run_episode


def save_checkpoint(agent, path, run_id, seed, wind, steps, checkpoint):
    agent.save(path)
    # Distinct IDs prevent the common evaluator from confusing final and best.
    eval_id = run_id if checkpoint == "final" else run_id + "__best"
    dump_json({"extra": {"run_id": eval_id, "train_seed": seed,
                         "train_wind": wind, "checkpoint": checkpoint,
                         "actual_env_steps": steps}}, path.with_suffix(".json"))


class TrainingCallback(BaseCallback):
    def __init__(self, algo, agent_class, run_id, seed, wind, val_env, val_seeds,
                 checkpoint_interval, best_path, ep_log, val_log):
        super().__init__()
        self.algo = algo
        self.agent_class = agent_class
        self.run_id = run_id
        self.seed = seed
        self.wind = wind
        self.val_env = val_env
        self.val_seeds = list(val_seeds)
        self.interval = checkpoint_interval
        self.next_checkpoint = checkpoint_interval
        self.best_path = best_path
        self.ep_log = ep_log
        self.val_log = val_log
        self.episodes = 0
        self.val_time = 0.0
        self.best_return = None
        self.best_step = None
        self.last_val_step = -1
        self.t0 = time.perf_counter()

    def _on_step(self):
        # Monitor adds 'episode' to info when an episode ends.
        for info in self.locals["infos"]:
            if "episode" not in info:
                continue
            ep = info["episode"]
            self.episodes += 1
            # SB3 collects random actions before learning_starts. After that,
            # exploration_rate is the epsilon used for the just-taken action.
            eps = None
            if self.algo == "dqn":
                eps = (1.0 if self.num_timesteps <= self.model.learning_starts
                       else self.model.exploration_rate)
            self.ep_log.write({"run_id": self.run_id, "algorithm": self.algo,
                               "train_seed": self.seed, "train_wind": self.wind,
                               "bins": None, "episode": self.episodes,
                               "env_steps": self.num_timesteps,
                               "episode_return": ep["r"], "episode_length": ep["l"],
                               "epsilon": None if eps is None else round(eps, 5),
                               "elapsed_seconds": round(time.perf_counter()-self.t0-self.val_time, 3)})
            self.ep_log.flush()
        return True

    def validate(self, step):
        start = time.perf_counter()
        agent = self.agent_class(self.model)
        returns = []
        for s in self.val_seeds:
            rec = run_episode(agent, self.val_env, s, deterministic=True)
            returns.append(rec["episode_return"])
            self.val_log.write({"run_id": self.run_id, "env_steps": step,
                                "eval_seed": s, "episode_return": rec["episode_return"],
                                "episode_length": rec["episode_length"], "outcome": rec["outcome"]})
        mean_return = sum(returns)/len(returns)
        if self.best_return is None or mean_return > self.best_return:
            self.best_return = mean_return
            self.best_step = step
            save_checkpoint(agent, self.best_path, self.run_id, self.seed,
                            self.wind, step, "best")
        self.last_val_step = step
        while self.next_checkpoint <= step:
            self.next_checkpoint += self.interval
        self.val_log.flush()
        self.val_time += time.perf_counter()-start
        print(f"[{self.run_id}] step {step:,}  val mean return {mean_return:.1f}", flush=True)

    def _on_rollout_start(self):
        # The previous rollout's gradient updates have already completed.
        if self.num_timesteps >= self.next_checkpoint:
            self.validate(self.num_timesteps)

    def _on_training_end(self):
        # Include the last model, after the final gradient update.
        if self.last_val_step != self.num_timesteps:
            self.validate(self.num_timesteps)


def train_deep(*, algo, seed, steps, wind, run_id, run_dir, model_path,
               config, env_factory, checkpoint_interval, val_seeds):
    if algo == "dqn":
        model_class, agent_class = DQN, DQNAgent
    elif algo == "ppo":
        model_class, agent_class = PPO, PPOAgent
    else:
        raise ValueError(f"Unknown deep algorithm: {algo}")
    val_seeds = list(val_seeds)
    if steps <= 0 or checkpoint_interval <= 0 or not val_seeds:
        raise ValueError("Positive steps and checkpoint_interval and nonempty val_seeds are required")

    run_dir = Path(run_dir)
    # train.py currently supplies a .npz path even for deep algorithms.
    # Convert it here to avoid changing the shared training entry point.
    model_path = Path(model_path).with_suffix(".zip")
    best_path = model_path.with_name(model_path.stem + "_best.zip")
    root = model_path.parent.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    params = dict(config)
    net_arch = params.pop("net_arch", [64, 64])
    env = Monitor(env_factory(wind=wind))
    val_env = None
    logger = None
    try:
        val_env = env_factory(wind=wind)
        model = model_class("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                    policy_kwargs=dict(net_arch=net_arch), **params)
        # SB3's own diagnostics (loss, exploration rate, learning rate, etc.).
        logger = configure(str(run_dir / "sb3"), ["csv"])
        model.set_logger(logger)
        with CSVLogger(run_dir / "episodes.csv", EPISODES_COLUMNS) as ep_log, \
             CSVLogger(run_dir / "validation.csv", VALIDATION_COLUMNS) as val_log:
            callback = TrainingCallback(algo, agent_class, run_id, seed, wind, val_env, val_seeds,
                                        checkpoint_interval, best_path, ep_log, val_log)
            model.learn(total_timesteps=steps, callback=callback,
                        log_interval=4 if algo == "dqn" else 1)
            # PPO logs the preceding update at the next iteration. Flush the
            # final update explicitly so its diagnostics are also saved.
            if algo == "ppo":
                logger.record("time/total_timesteps", model.num_timesteps)
                logger.dump(step=model.num_timesteps)
            train_seconds = time.perf_counter()-callback.t0-callback.val_time
        actual_steps = int(model.num_timesteps)
        save_checkpoint(agent_class(model), model_path, run_id, seed, wind,
                        actual_steps, "final")
        return {"actual_env_steps": actual_steps, "episodes": callback.episodes,
                "train_seconds": round(train_seconds, 3),
                "validation_seconds": round(callback.val_time, 3),
                "best_val_return": callback.best_return, "best_val_step": callback.best_step,
                "model_path": str(model_path.relative_to(root)),
                "best_model_path": str(best_path.relative_to(root))}
    finally:
        if logger is not None:
            logger.close()
        if val_env is not None:
            val_env.close()
        env.close()
