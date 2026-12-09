from __future__ import annotations

from .base import TabularAgent


class MonteCarloAgent(TabularAgent):
    """On-policy every-visit Monte Carlo control with a constant step size.

    After an episode, walking backwards, ``G = r + gamma * G`` and ``Q[s,a] += alpha * (G - Q[s,a])`` for
    every visited pair. If the episode ended by the time limit the return is the truncated return
    (no bootstrap), which is a possible source of bias compared with an unlimited task.
    """

    name = "monte_carlo"
    episode_based = True

    def __init__(self, *args, alpha=0.05, **kwargs):
        super().__init__(*args, alpha=alpha, **kwargs)
        self._traj: list[tuple] = []

    def start_episode(self) -> None:
        self._traj = []

    def observe(self, state, action, reward, next_state, next_action, terminated) -> None:
        self._traj.append((state, action, reward))

    def end_episode(self) -> float:
        G = 0.0
        for state, action, reward in reversed(self._traj):
            G = reward + self.gamma * G
            key = state + (action,)
            q = float(self.q[key])
            self.q[key] = q + self.alpha * (G - q)
            self.visits[key] += 1
        self._traj = []
        return G  # return of the first step of the episode
