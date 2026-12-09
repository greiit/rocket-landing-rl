from __future__ import annotations

from algorithms.base import Agent
from environment.discretization import N_ACTIONS
from utils.rng import derive_rng


class RandomAgent(Agent):
    """Uniformly random action; stays random even when ``deterministic=True`` (plan, section 5)."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed_value = int(seed)
        self.rng = derive_rng(self.seed_value, 0)

    def act(self, obs, deterministic: bool = True) -> int:
        return int(self.rng.integers(N_ACTIONS))

    def seed(self, seed: int) -> None:
        self.rng = derive_rng(self.seed_value, 1, int(seed))
