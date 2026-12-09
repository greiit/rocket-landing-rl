from __future__ import annotations

import numpy as np


def derive_rng(*ints: int) -> np.random.Generator:
    """Independent, reproducible RNG from a list of integers.

    Used instead of ``default_rng(seed)`` for the agent so that its stream is never identical to the
    environment's own stream created from the same seed.
    """
    return np.random.default_rng(np.random.SeedSequence([int(i) & 0xFFFFFFFF for i in ints]))
