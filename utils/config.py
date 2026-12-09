from __future__ import annotations

from pathlib import Path

from .io import load_yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path=None) -> dict:
    return load_yaml(path or DEFAULT_CONFIG_PATH)


def seed_range(bounds) -> list[int]:
    """``[a, b]`` (inclusive) -> ``[a, a+1, ..., b]``."""
    a, b = bounds
    return list(range(int(a), int(b) + 1))
