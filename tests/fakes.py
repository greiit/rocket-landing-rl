"""Gymnasium-free stand-ins for LunarLander, so that the whole pipeline can be tested without Box2D."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class _Space:
    n = 4


class FakeLanderEnv:
    """Toy 1-D lander with the LunarLander API surface the project relies on.

    Action 2 pushes up, 1/3 push sideways. Touching the ground slowly over the pad = rest (reward +100,
    ``lander.awake`` False); too fast = crash (``game_over``, -100); ``|x| >= 1`` = out of bounds.
    """

    action_space = _Space()

    def __init__(self, max_steps=200, wind="none", render_mode=None):
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.wind = wind
        self.game_over = False
        self.lander = SimpleNamespace(awake=True)
        self.helipad_x1, self.helipad_x2 = 8.0, 12.0
        self.unwrapped = self
        self._t = 0

    def reset(self, seed=None):
        if seed is not None or not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(seed)
        self.x = float(self._rng.uniform(-0.3, 0.3))
        self.y, self.vx, self.vy = 1.4, 0.0, -0.05
        self.game_over, self.lander.awake, self._t = False, True, 0
        return self._obs(0, 0), {}

    def _obs(self, l, r):
        return np.array([self.x, self.y, self.vx, self.vy, 0.0, 0.0, l, r], dtype=np.float32)

    def step(self, action):
        self._t += 1
        self.vy -= 0.01
        if action == 2:
            self.vy += 0.02
        elif action == 1:
            self.vx += 0.01
        elif action == 3:
            self.vx -= 0.01
        self.x += self.vx * 0.1
        self.y += self.vy * 0.1
        reward, terminated = -0.1 - (0.3 if action == 2 else 0.0), False
        legs = (0, 0)
        if self.y <= 0.0:
            self.y = 0.0
            terminated = True
            if abs(self.vy) < 0.1 and abs(self.x) <= 0.2:
                self.lander.awake, reward, legs = False, 100.0, (1, 1)
            else:
                self.game_over, reward = True, -100.0
        elif abs(self.x) >= 1.0:
            terminated, reward = True, -100.0
        truncated = (not terminated) and self._t >= self.max_steps
        return self._obs(*legs), reward, terminated, truncated, {}

    def render(self):
        return np.full((120, 180, 3), 40 + self._t % 200, dtype=np.uint8)

    def close(self):
        pass


class BanditEnv:
    """Fixed observation, 5 steps per episode, reward 1 for action 2 only -> every method must learn action 2."""

    action_space = _Space()

    def __init__(self, wind="none", length=5, render_mode=None):
        self.length, self._t, self.unwrapped = length, 0, self
        self.game_over, self.lander = False, SimpleNamespace(awake=True)

    def reset(self, seed=None):
        self._t = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        self._t += 1
        terminated = self._t >= self.length
        return np.zeros(8, dtype=np.float32), 1.0 if action == 2 else 0.0, terminated, False, {}

    def close(self):
        pass


def fake_factory(wind="none", render_mode=None):
    return FakeLanderEnv(wind=wind, render_mode=render_mode)


def bandit_factory(wind="none", render_mode=None):
    return BanditEnv(wind=wind)
