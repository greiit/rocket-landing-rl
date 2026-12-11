"""Adapter for Gymnasium's built-in LunarLander heuristic (MIT-licensed Gymnasium).
The project uses discrete actions. The upstream heuristic reads env.continuous.
"""
from types import SimpleNamespace
from algorithms.base import Agent

class HeuristicAgent(Agent):
    name = "heuristic"
    def __init__(self, env=None):
        self.env = getattr(env,"unwrapped",env) if env is not None else SimpleNamespace(continuous=False)

    def act(self, obs, deterministic=True):
        from gymnasium.envs.box2d.lunar_lander import heuristic
        return int(heuristic(self.env,obs))
