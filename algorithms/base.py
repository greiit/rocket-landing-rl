"""Agent interface (plan, 4.2) and the shared tabular machinery."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from environment.discretization import N_ACTIONS, Discretizer
from utils.rng import derive_rng


class Agent(ABC):
    """Common interface of all seven agents."""

    name = "agent"

    @abstractmethod
    def act(self, obs, deterministic: bool = True) -> int:
        ...

    def save(self, path) -> None:  # baselines have nothing to save
        pass

    def seed(self, seed: int) -> None:
        """Re-seed the agent's own randomness (called by the evaluator before every test episode)."""


def linear_epsilon(step: int, total_steps: int, start: float, final: float, decay_fraction: float) -> float:
    """Linear decay from ``start`` to ``final`` over ``decay_fraction * total_steps`` environment steps."""
    decay_steps = max(1.0, decay_fraction * total_steps)
    frac = min(max(step / decay_steps, 0.0), 1.0)
    return start + frac * (final - start)


class TabularAgent(Agent):
    """Q-table agent over the discretised observation. Subclasses implement the learning rule."""

    name = "tabular"
    episode_based = False  # True for Monte Carlo (learns after the episode ends)

    def __init__(self, bins=5, alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_final=0.05,
                 decay_fraction=0.8, seed=0, discretizer: Discretizer | None = None):
        self.disc = discretizer or Discretizer(bins)
        self.bins = self.disc.bins
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_final = float(epsilon_final)
        self.decay_fraction = float(decay_fraction)
        self.seed_value = int(seed)
        self.epsilon = self.epsilon_start
        self.q = np.zeros(self.disc.q_shape, dtype=np.float32)
        self.visits = np.zeros(self.disc.q_shape, dtype=np.uint32)  # how often each (s, a) was updated
        self.rng = derive_rng(self.seed_value, 0)

    # ---------------------------------------------------------------- acting
    def encode(self, obs) -> tuple:
        return self.disc.state_index(obs)

    def greedy_action(self, state: tuple) -> int:
        """argmax of Q; ties are broken uniformly at random with the agent's own RNG."""
        q = self.q[state]
        best = np.flatnonzero(q == q.max())
        if len(best) == 1:
            return int(best[0])
        return int(self.rng.choice(best))

    def epsilon_greedy(self, state: tuple) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy_action(state)

    def act(self, obs, deterministic: bool = True) -> int:
        state = self.encode(obs)
        return self.greedy_action(state) if deterministic else self.epsilon_greedy(state)

    def seed(self, seed: int) -> None:
        self.rng = derive_rng(self.seed_value, 1, int(seed))

    # ---------------------------------------------------------------- learning hooks
    def start_episode(self) -> None:
        pass

    def observe(self, state, action, reward, next_state, next_action, terminated) -> None:
        """One transition. ``next_action`` was already chosen epsilon-greedily in ``next_state``."""
        raise NotImplementedError

    def end_episode(self) -> None:
        pass

    # ---------------------------------------------------------------- coverage
    def coverage(self) -> dict:
        visited_sa = int(np.count_nonzero(self.visits))
        visited_s = int(np.count_nonzero(self.visits.reshape(-1, N_ACTIONS).any(axis=1)))
        return {
            "visited_states": visited_s,
            "visited_state_actions": visited_sa,
            "state_coverage": visited_s / self.disc.n_states,
            "state_action_coverage": visited_sa / self.disc.n_state_actions,
        }

    # ---------------------------------------------------------------- persistence
    def hyperparams(self) -> dict:
        return {
            "alpha": self.alpha, "gamma": self.gamma, "epsilon_start": self.epsilon_start,
            "epsilon_final": self.epsilon_final, "decay_fraction": self.decay_fraction,
            "bins": self.bins, "seed": self.seed_value,
        }

    def save(self, path, extra: dict | None = None, q=None) -> Path:
        """Writes ``<path>.npz`` (Q-table, visit counts) and ``<path>.json`` (bounds, parameters, seed)."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, q=self.q if q is None else q, visits=self.visits)
        meta = {"algo": self.name, "params": self.hyperparams(), "discretizer": self.disc.to_dict(),
                "extra": extra or {}}
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        return path

    @classmethod
    def load(cls, path) -> "TabularAgent":
        path = Path(path)
        with open(path.with_suffix(".json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta["algo"] != cls.name:
            raise ValueError(f"{path} holds a {meta['algo']} model, not {cls.name}")
        p = meta["params"]
        agent = cls(bins=p["bins"], alpha=p["alpha"], gamma=p["gamma"], epsilon_start=p["epsilon_start"],
                    epsilon_final=p["epsilon_final"], decay_fraction=p["decay_fraction"], seed=p["seed"],
                    discretizer=Discretizer.from_dict(meta["discretizer"]))
        with np.load(path) as data:
            if data["q"].shape != agent.disc.q_shape:
                raise ValueError(f"Q-table shape {data['q'].shape} does not match bins={agent.bins}")
            agent.q = data["q"].astype(np.float32)
            agent.visits = data["visits"].astype(np.uint32)
        agent.epsilon = agent.epsilon_final
        agent.loaded_meta = meta
        return agent
