import numpy as np
import pytest

from environment.discretization import DEFAULT_HIGH, DEFAULT_LOW, Discretizer, observation_stats


@pytest.mark.parametrize("bins,states,entries", [(3, 2916, 11664), (5, 62500, 250000), (7, 470596, 1882384)])
def test_table_sizes_match_plan(bins, states, entries):
    d = Discretizer(bins)
    assert d.n_states == states and d.n_state_actions == entries
    assert d.q_shape == (bins,) * 6 + (2, 2, 4)


def test_matches_np_digitize_on_random_values_and_edges():
    d = Discretizer(5)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-3, 3, size=(500, 8))
    obs[:, 6:] = rng.integers(0, 2, size=(500, 2))
    for o in obs:
        expected = [int(np.digitize(o[i], np.linspace(DEFAULT_LOW[i], DEFAULT_HIGH[i], 6)[1:-1])) for i in range(6)]
        assert list(d.state_index(o)[:6]) == expected
    # exact edge values go to the upper interval (np.digitize convention)
    edge = np.zeros(8); edge[0] = d._edges[0][1]
    assert d.state_index(edge)[0] == int(np.digitize(edge[0], d._edges[0]))


def test_extreme_values_fall_into_outer_bins_without_error():
    d = Discretizer(5)
    big = np.array([1e9, -1e9, np.inf, -np.inf, 50, -50, 1, 1], dtype=np.float32)
    s = d.state_index(big)
    assert s == (4, 0, 4, 0, 4, 0, 1, 1)
    assert all(0 <= v < 5 for v in s[:6])


def test_nan_and_wrong_shape_rejected():
    d = Discretizer(5)
    with pytest.raises(ValueError):
        d.state_index(np.full(8, np.nan))
    with pytest.raises(ValueError):
        d.state_index(np.zeros(7))


def test_contacts_binary():
    d = Discretizer(3)
    o = np.zeros(8); o[6] = 1.0
    assert d.state_index(o)[6:] == (1, 0)


def test_batch_equals_single():
    d = Discretizer(7)
    obs = np.random.default_rng(1).uniform(-2, 2, size=(50, 8)); obs[:, 6:] = (obs[:, 6:] > 0)
    assert [tuple(r) for r in d.batch_state_index(obs)] == [d.state_index(o) for o in obs]


def test_roundtrip_and_validation():
    d = Discretizer(4)
    d2 = Discretizer.from_dict(d.to_dict())
    assert d2.bins == 4 and np.allclose(d2.low, d.low)
    with pytest.raises(ValueError):
        Discretizer(1)
    with pytest.raises(ValueError):
        Discretizer(5, low=[0] * 6, high=[0] * 6)


def test_observation_stats_saturation():
    obs = np.zeros((10, 8)); obs[:2, 0] = 5.0
    st = observation_stats(obs)
    assert st["x"]["above_high"] == pytest.approx(0.2) and st["y"]["below_low"] == 0.0
