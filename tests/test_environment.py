import sys
from types import SimpleNamespace

import numpy as np
import pytest

from environment.wind import WIND_LEVELS, WIND_PRESETS, wind_kwargs


def test_wind_presets_match_plan():
    assert WIND_LEVELS == ("none", "weak", "moderate", "strong")
    assert wind_kwargs("none") == {"enable_wind": False, "wind_power": 0.0, "turbulence_power": 0.0}
    assert [(WIND_PRESETS[k]["wind_power"], WIND_PRESETS[k]["turbulence_power"]) for k in WIND_LEVELS[1:]] == [(5.0, 0.5), (10.0, 1.0), (15.0, 1.5)]
    with pytest.raises(ValueError):
        wind_kwargs("hurricane")


def test_wind_kwargs_returns_a_copy():
    wind_kwargs("weak")["wind_power"] = 99
    assert WIND_PRESETS["weak"]["wind_power"] == 5.0


def test_make_env_passes_identical_settings_except_wind(monkeypatch):
    seen = []
    fake_gym = SimpleNamespace(make=lambda env_id, **kw: seen.append((env_id, kw)) or object())
    monkeypatch.setitem(sys.modules, "gymnasium", fake_gym)
    from environment.lunar_lander import make_env
    for w in WIND_LEVELS:
        make_env(w, render_mode="rgb_array")
    ids = {s[0] for s in seen}
    assert ids == {"LunarLander-v3"}
    common = [{k: v for k, v in kw.items() if k not in ("enable_wind", "wind_power", "turbulence_power")} for _, kw in seen]
    assert all(c == common[0] for c in common)
    assert common[0]["continuous"] is False and common[0]["gravity"] == -10.0 and common[0]["max_episode_steps"] == 1000
    assert [kw["enable_wind"] for _, kw in seen] == [False, True, True, True]


# --- real Gymnasium (skipped where Box2D is not installed; run these on your machine) -------------------------------
def test_real_smoke_test_from_plan():
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("Box2D")
    from environment.lunar_lander import make_env
    env = make_env("none")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (8,) and env.action_space.n == 4
    env.step(0); env.close()


def test_real_seed_reproduces_initial_observation_and_random_agent_finishes_at_all_winds():
    pytest.importorskip("gymnasium"); pytest.importorskip("Box2D")
    from baselines.random_agent import RandomAgent
    from environment.lunar_lander import make_env
    from utils.rollout import run_episode
    a, b = make_env("none"), make_env("none")
    assert np.array_equal(a.reset(seed=7)[0], b.reset(seed=7)[0])
    for w in WIND_LEVELS:
        env = make_env(w)
        rec = run_episode(RandomAgent(0), env, 1)
        assert rec["outcome"] in ("success", "crash", "out_of_bounds", "timeout", "other") and rec["episode_length"] <= 1000


def test_real_lander_has_attributes_used_by_outcome_classifier():
    pytest.importorskip("gymnasium"); pytest.importorskip("Box2D")
    from environment.lunar_lander import make_env
    from environment.outcome import helipad_range
    env = make_env("none"); env.reset(seed=0)
    u = env.unwrapped
    assert hasattr(u, "game_over") and hasattr(u.lander, "awake") and hasattr(u, "helipad_x1")
    assert helipad_range(env) == pytest.approx((-0.2, 0.2))
