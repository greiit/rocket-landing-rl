"""PPO agent using Stable-Baselines3 and the common Agent interface."""
from pathlib import Path

from stable_baselines3 import PPO

from .base import Agent


class PPOAgent(Agent):
    name = "ppo"

    def __init__(self, model):
        self.model = model

    def act(self, obs, deterministic=True):
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return int(action.item())

    def save(self, path):
        path = Path(path).with_suffix(".zip")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    @classmethod
    def load(cls, path):
        model = PPO.load(path, device="cpu")
        return cls(model)
