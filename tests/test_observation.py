"""Tests for autoscale_rl.observation (Module 4)."""

import math

import numpy as np
import pytest

from autoscale_rl.config import ClusterConfig, WorkloadConfig
from autoscale_rl.observation import (
    OBS_DIM,
    OBS_NAMES,
    Discretizer,
    ObservationConfig,
    build_observation,
    hour_of_day,
    observation_bounds,
)
from autoscale_rl.simulator import SimulatorConfig, simulate_step

CL = ClusterConfig()
WL = WorkloadConfig()
OC = ObservationConfig()


def obs(n, d, prev=None, t=0, cfg=OC):
    return build_observation(n, d, prev, t, CL, WL, cfg)


# ----------------------------------------------------------------- continuous vector
def test_shape_dtype_names():
    o = obs(10, 900.0)
    assert o.shape == (OBS_DIM,) and o.dtype == np.float32
    assert OBS_NAMES == ("cpu_util", "server_frac", "demand_frac", "demand_delta", "tod_sin", "tod_cos")


def test_hand_example():
    o = obs(10, 900.0, prev=850.0, t=0)
    assert o[0] == pytest.approx(0.9, abs=1e-6)
    assert o[1] == pytest.approx(0.5)
    assert o[2] == pytest.approx(900 / 1700, abs=1e-6)
    assert o[3] == pytest.approx(50 / 1700, abs=1e-6)
    assert (o[4], o[5]) == pytest.approx((0.0, 1.0), abs=1e-6)


@pytest.mark.parametrize("t,hour,sin,cos", [(0, 0.0, 0, 1), (72, 6.0, 1, 0), (144, 12.0, 0, -1),
                                            (216, 18.0, -1, 0), (288, 0.0, 0, 1), (300, 1.0, None, None)])
def test_time_of_day(t, hour, sin, cos):
    assert hour_of_day(t, WL) == pytest.approx(hour)
    o = obs(5, 100.0, t=t)
    if sin is not None:
        assert (o[4], o[5]) == pytest.approx((sin, cos), abs=1e-6)
    assert o[4] ** 2 + o[5] ** 2 == pytest.approx(1.0, abs=1e-6)


def test_first_step_delta_is_zero_and_clipping():
    assert obs(5, 300.0, prev=None)[3] == 0.0
    o = obs(1, 1615.0, prev=0.0)                 # util 16.15 -> 2.0; delta 0.95
    assert o[0] == pytest.approx(OC.util_clip)
    big = build_observation(1, 1e6, 0.0, 0, CL, WL, OC)
    assert big[2] == pytest.approx(OC.demand_clip) and big[3] == pytest.approx(1.0)
    assert obs(5, 0.0, prev=1e6)[3] == pytest.approx(-1.0)


def test_observations_always_inside_bounds():
    low, high = observation_bounds(CL, OC)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(1, 21))
        d, p = rng.uniform(0, 2500, 2)
        o = obs(n, d, prev=p, t=int(rng.integers(0, 600)))
        assert np.all(o >= low) and np.all(o <= high)


# ----------------------------------------------------------------- discretiser
D = Discretizer(CL, OC)


def test_state_space_size():
    assert D.shape == (6, 20, 3, 1) and D.n_states == 360
    assert Discretizer(CL, ObservationConfig(time_bins=4)).n_states == 1440


@pytest.mark.parametrize("u,b", [(0.0, 0), (0.2, 0), (0.30, 0), (0.31, 1), (0.5, 1), (0.6, 2),
                                 (0.85, 3), (0.851, 4), (1.0, 4), (1.01, 5), (2.0, 5)])
def test_util_bins_right_closed(u, b):
    assert D.util_bin(u) == b
    assert D.util_bin(np.float32(u)) == b       # survives float32 storage


@pytest.mark.parametrize("delta,b", [(0.04, 2), (-0.04, 0), (0.0, 1), (0.03, 1), (-0.03, 1), (0.0301, 2)])
def test_trend_bins(delta, b):
    assert D.trend_bin(delta) == b


def test_servers_index_exact_for_every_count():
    for n in range(1, 21):
        o = obs(n, 100.0)
        assert D.to_tuple(o)[1] == n - 1


def test_time_bins():
    d4 = Discretizer(CL, ObservationConfig(time_bins=4))
    bins = [d4.to_tuple(obs(5, 100.0, t=t))[3] for t in (0, 72, 144, 216, 287)]
    assert bins == [0, 1, 2, 3, 3]
    assert D.to_tuple(obs(5, 100.0, t=150))[3] == 0


def test_index_roundtrip_and_range():
    rng = np.random.default_rng(1)
    d4 = Discretizer(CL, ObservationConfig(time_bins=4))
    for _ in range(500):
        o = obs(int(rng.integers(1, 21)), rng.uniform(0, 2000), rng.uniform(0, 2000), int(rng.integers(0, 288)))
        for disc in (D, d4):
            idx = disc(o)
            assert 0 <= idx < disc.n_states
            assert disc.from_index(idx) == disc.to_tuple(o)


def test_util_bins_agree_with_simulator_flags():
    """Bin 0 <-> util <= over_util; bins 4-5 <-> SLA violation; bin 5 <-> demand dropped."""
    sim = SimulatorConfig()
    rng = np.random.default_rng(2)
    for _ in range(3000):
        n = int(rng.integers(1, 21))
        d = rng.uniform(0, 2 * n * CL.server_capacity)
        o = simulate_step(n, d, CL, sim)
        if min(abs(o.cpu_util - e) for e in OC.util_edges) < 1e-5:
            continue                               # skip float-boundary cases
        b = D.to_tuple(obs(n, d))[0]
        assert (b >= 4) == o.sla_violation
        assert (b == 5) == o.under_provisioned
        assert (b == 0) == (o.cpu_util < sim.over_util)


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        D(np.zeros(5))


@pytest.mark.parametrize("kw", [{"util_clip": 1.0}, {"demand_clip": 0.5}, {"trend_threshold": 0.0},
                                {"util_edges": (0.5, 0.3)}, {"util_edges": (0.3, 2.5)}, {"util_edges": ()},
                                {"time_bins": 0}, {"time_bins": 1.5}, {"time_bins": True}])
def test_invalid_observation_config(kw):
    with pytest.raises(ValueError):
        ObservationConfig(**kw)


def test_observation_config_from_dict():
    c = ObservationConfig.from_dict({"util_edges": [0.3, 0.6, 0.85], "time_bins": 2})
    assert c.util_edges == (0.3, 0.6, 0.85) and Discretizer(CL, c).n_states == 4 * 20 * 3 * 2
    assert ObservationConfig.from_dict(c.to_dict()) == c
    with pytest.raises(ValueError):
        ObservationConfig.from_dict({"util_clipp": 2})
