"""Environment factory shared by every algorithm (plan, section 4.1)."""
from __future__ import annotations

from .wind import wind_kwargs

ENV_ID = "LunarLander-v3"
GRAVITY = -10.0
MAX_EPISODE_STEPS = 1000
N_ACTIONS = 4


def make_env(wind: str = "none", render_mode: str | None = None):
    """Return a Gymnasium LunarLander environment with the selected wind preset.

    Everything except the wind is identical for all algorithms: discrete actions,
    gravity -10, the unmodified reward and a 1000-step time limit.

    ``render_mode``: ``None`` for training/evaluation, ``"human"`` for a live window,
    ``"rgb_array"`` for recording frames.
    """
    import gymnasium as gym  # imported lazily so that the rest of the package works without Box2D

    return gym.make(
        ENV_ID,
        continuous=False,
        gravity=GRAVITY,
        max_episode_steps=MAX_EPISODE_STEPS,
        render_mode=render_mode,
        **wind_kwargs(wind),
    )
