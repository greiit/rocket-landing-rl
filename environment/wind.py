"""Wind presets (plan, section 4.3).

The numbers are *simulator* parameters of Gymnasium LunarLander
(``wind_power`` / ``turbulence_power``), not metres per second.
"""
from __future__ import annotations

WIND_LEVELS = ("none", "weak", "moderate", "strong")

WIND_PRESETS: dict[str, dict] = {
    "none": {"enable_wind": False, "wind_power": 0.0, "turbulence_power": 0.0},
    "weak": {"enable_wind": True, "wind_power": 5.0, "turbulence_power": 0.5},
    "moderate": {"enable_wind": True, "wind_power": 10.0, "turbulence_power": 1.0},
    "strong": {"enable_wind": True, "wind_power": 15.0, "turbulence_power": 1.5},
}


def wind_kwargs(preset: str) -> dict:
    """Keyword arguments for ``gym.make("LunarLander-v3", ...)`` for a preset."""
    if preset not in WIND_PRESETS:
        raise ValueError(f"Unknown wind preset {preset!r}; expected one of {WIND_LEVELS}")
    return dict(WIND_PRESETS[preset])
