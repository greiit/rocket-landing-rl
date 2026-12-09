"""Common episode-outcome criterion (plan, section 5, "Критерии исхода").

Outcomes are mutually exclusive, with priority
``crash -> out_of_bounds -> success -> timeout -> other``.

* ``crash``          - the physics engine set ``game_over`` (lander body touched the ground).
* ``out_of_bounds``  - the episode terminated with ``|x| >= 1`` (and was not a crash).
* ``success``        - terminated because the lander came to rest (``lander.awake`` is False),
                       both legs touch the ground and the lander is over the landing pad.
* ``timeout``        - only ``truncated`` (time limit), no true termination.
* ``other``          - everything else, e.g. coming to rest away from the pad.

This relies on *internal* attributes of Gymnasium's LunarLander (``game_over``,
``lander.awake``, ``helipad_x1/x2``). They are covered by ``tests/test_evaluation.py`` and by
``python -m tools.verify_env`` against the installed Gymnasium version.
"""
from __future__ import annotations

import numpy as np

OUTCOMES = ("success", "crash", "out_of_bounds", "timeout", "other")

# Geometry of LunarLander (gymnasium/envs/box2d/lunar_lander.py): VIEWPORT_W / SCALE = 600 / 30
_WORLD_W = 600 / 30.0
# default pad: chunk_x[CHUNKS // 2 - 1] .. chunk_x[CHUNKS // 2 + 1] -> x in [8, 12] -> [-0.2, 0.2]
_DEFAULT_PAD = (-0.2, 0.2)


def helipad_range(env) -> tuple[float, float]:
    """Landing pad as a range of the *normalised* x observation."""
    u = getattr(env, "unwrapped", env)
    x1 = getattr(u, "helipad_x1", None)
    x2 = getattr(u, "helipad_x2", None)
    if x1 is None or x2 is None:
        return _DEFAULT_PAD
    half = _WORLD_W / 2.0
    return (float(x1) - half) / half, (float(x2) - half) / half


def classify_outcome(obs, terminated: bool, truncated: bool, env) -> str:
    """Classify the end of an episode. ``obs`` is the *last* observation returned by ``step``."""
    u = getattr(env, "unwrapped", env)
    obs = np.asarray(obs, dtype=np.float64)

    if terminated and bool(getattr(u, "game_over", False)):
        return "crash"
    if terminated and abs(obs[0]) >= 1.0:
        return "out_of_bounds"
    if terminated:
        lander = getattr(u, "lander", None)
        at_rest = lander is not None and not bool(lander.awake)
        legs = obs[6] > 0.5 and obs[7] > 0.5
        lo, hi = helipad_range(env)
        on_pad = lo <= obs[0] <= hi
        if at_rest and legs and on_pad:
            return "success"
        return "other"
    if truncated:
        return "timeout"
    return "other"  # episode not finished; callers should not classify unfinished episodes
