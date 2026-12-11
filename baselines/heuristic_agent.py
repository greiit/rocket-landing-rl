"""Adapter for Gymnasium's built-in LunarLander heuristic."""

from types import SimpleNamespace
from algorithms.base import Agent


class HeuristicAgent(Agent):
    name = "heuristic"

    def __init__(self, env=None):
        if env is None:
            self.env = SimpleNamespace(continuous=False)
            self.env.unwrapped = self.env
        else:
            self.env = env

    def act(self, obs, deterministic=True):
        from gymnasium.envs.box2d.lunar_lander import heuristic
        return int(heuristic(self.env, obs))