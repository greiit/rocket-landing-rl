"""State-space discretisation for the tabular methods (plan, section 6.1).

Observation: ``[x, y, vx, vy, angle, angular_velocity, left_contact, right_contact]``.
The first six values are continuous and are split into ``bins`` equal-width intervals inside
``[low, high]``; values outside the range fall into the first/last interval. The two leg
contacts are binary. Only the number of bins changes between experiments (E2): the ranges are
fixed once, after the calibration run (``python -m tools.calibrate_bins``).
"""
from __future__ import annotations

import numpy as np

CONTINUOUS_NAMES = ("x", "y", "vx", "vy", "angle", "angular_velocity")
DEFAULT_LOW = (-1.0, -0.2, -2.0, -2.0, -1.0, -2.0)
DEFAULT_HIGH = (1.0, 1.5, 2.0, 2.0, 1.0, 2.0)
N_ACTIONS = 4


class Discretizer:
    """Maps an 8-d observation to a tuple of 8 integers (6 bin indices + 2 contact flags)."""

    def __init__(self, bins: int = 5, low=DEFAULT_LOW, high=DEFAULT_HIGH):
        bins = int(bins)
        if bins < 2:
            raise ValueError("bins must be >= 2")
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)
        if low.shape != (6,) or high.shape != (6,):
            raise ValueError("low/high must have 6 values (continuous observation components)")
        if not np.all(high > low):
            raise ValueError("every high must be greater than low")
        self.bins = bins
        self.low = low
        self.high = high
        # inner edges, as in the plan: np.linspace(low, high, bins + 1)[1:-1]
        self._edges = np.stack([np.linspace(l, h, bins + 1)[1:-1] for l, h in zip(low, high)])

    # ------------------------------------------------------------------ shapes
    @property
    def state_shape(self) -> tuple[int, ...]:
        return (self.bins,) * 6 + (2, 2)

    @property
    def q_shape(self) -> tuple[int, ...]:
        return self.state_shape + (N_ACTIONS,)

    @property
    def n_states(self) -> int:
        return int(np.prod(self.state_shape))

    @property
    def n_state_actions(self) -> int:
        return self.n_states * N_ACTIONS

    # ------------------------------------------------------------------ mapping
    def state_index(self, obs) -> tuple[int, ...]:
        """Discretise one observation. Never raises on extreme values (inf is clipped to an edge bin)."""
        o = np.asarray(obs, dtype=np.float64)
        if o.shape != (8,):
            raise ValueError(f"expected an observation of shape (8,), got {o.shape}")
        if np.isnan(o).any():
            raise ValueError("observation contains NaN")
        # number of inner edges <= value == np.digitize(value, edges), i.e. 0 .. bins-1
        idx = (o[:6, None] >= self._edges).sum(axis=1).tolist()
        idx.append(1 if o[6] > 0.5 else 0)
        idx.append(1 if o[7] > 0.5 else 0)
        return tuple(idx)

    def batch_state_index(self, obs_batch) -> np.ndarray:
        """Vectorised version for an array of shape (N, 8) -> (N, 8) integer array."""
        o = np.asarray(obs_batch, dtype=np.float64)
        cont = (o[:, :6, None] >= self._edges[None]).sum(axis=2)
        contacts = (o[:, 6:8] > 0.5).astype(int)
        return np.concatenate([cont, contacts], axis=1)

    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> dict:
        return {
            "bins": self.bins,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "names": list(CONTINUOUS_NAMES),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Discretizer":
        return cls(bins=d["bins"], low=d["low"], high=d["high"])


def observation_stats(obs_batch, low=DEFAULT_LOW, high=DEFAULT_HIGH) -> dict:
    """Calibration helper: how many observations of a pilot run fall outside the chosen ranges.

    Returns, per continuous component, the fraction below ``low`` / above ``high``
    (saturation) and the 1st / 50th / 99th percentiles, so that the ranges can be adjusted
    *once* before the main experiments.
    """
    o = np.asarray(obs_batch, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    out = {}
    for i, name in enumerate(CONTINUOUS_NAMES):
        col = o[:, i]
        p1, p50, p99 = np.percentile(col, [1, 50, 99])
        out[name] = {
            "below_low": float(np.mean(col < low[i])),
            "above_high": float(np.mean(col > high[i])),
            "min": float(col.min()),
            "max": float(col.max()),
            "p1": float(p1),
            "p50": float(p50),
            "p99": float(p99),
        }
    return out
