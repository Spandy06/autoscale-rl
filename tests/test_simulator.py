"""Tests for autoscale_rl.simulator (Module 3)."""

import math

import numpy as np
import pytest

from autoscale_rl.config import ClusterConfig
from autoscale_rl.simulator import (
    ACTION_DOWN,
    ACTION_HOLD,
    ACTION_UP,
    ACTIONS,
    N_ACTIONS,
    SimulatorConfig,
    apply_action,
    load_simulator_config,
    required_servers,
    simulate_step,
    transition,
    validate_action,
)
from autoscale_rl.workloads import SCENARIOS, generate_workload

CL = ClusterConfig()          # 1..20 servers, 100 req/s, sla 0.85, D_max 1700
SIM = SimulatorConfig()       # over_util 0.30, price 1.0


# ----------------------------------------------------------------- actions
def test_action_encoding():
    assert (ACTION_DOWN, ACTION_HOLD, ACTION_UP) == (0, 1, 2)
    assert ACTIONS == (0, 1, 2) and N_ACTIONS == 3


@pytest.mark.parametrize("n,a,expected", [(10, 0, 9), (10, 1, 10), (10, 2, 11),
                                          (1, 0, 1), (1, 2, 2), (20, 2, 20), (20, 0, 19)])
def test_apply_action_and_clipping(n, a, expected):
    assert apply_action(n, a, CL) == expected


def test_apply_action_accepts_numpy_ints():
    assert apply_action(np.int64(5), np.int32(2), CL) == 6
    assert isinstance(apply_action(np.int64(5), 1, CL), int)


@pytest.mark.parametrize("bad", [3, -1, 1.0, True, "1", None, 2.5])
def test_invalid_action_raises(bad):
    with pytest.raises(ValueError):
        apply_action(5, bad, CL)
    with pytest.raises(ValueError):
        validate_action(bad)


@pytest.mark.parametrize("bad_n", [0, 21, -3, 5.0, True])
def test_servers_out_of_bounds_raise(bad_n):
    with pytest.raises(ValueError):
        apply_action(bad_n, ACTION_HOLD, CL)
    with pytest.raises(ValueError):
        simulate_step(bad_n, 100.0, CL, SIM)


# ----------------------------------------------------------------- hand-computed steps
def test_hand_example_sla_violation():
    o = simulate_step(10, 900.0, CL, SIM)
    assert o.capacity == 1000.0
    assert o.cpu_util == pytest.approx(0.9)
    assert o.sla_violation and not o.over_provisioned and not o.under_provisioned
    assert o.served == 900.0 and o.dropped == 0.0
    assert o.cost == 10.0 and o.required_servers == 11
    assert o.server_fraction == pytest.approx(0.5) and o.dropped_fraction == 0.0


def test_hand_example_over_provisioned():
    o = simulate_step(2, 50.0, CL, SIM)
    assert o.cpu_util == pytest.approx(0.25)
    assert o.over_provisioned and not o.sla_violation
    assert o.required_servers == 1


def test_hand_example_overload_drops_demand():
    o = simulate_step(5, 700.0, CL, SIM)
    assert o.cpu_util == pytest.approx(1.4)
    assert o.served == 500.0 and o.dropped == 200.0
    assert o.under_provisioned and o.sla_violation
    assert o.dropped_fraction == pytest.approx(200.0 / 1700.0)


def test_util_exactly_at_sla_threshold_is_not_violation():
    o = simulate_step(10, 850.0, CL, SIM)
    assert o.cpu_util == pytest.approx(0.85)
    assert not o.sla_violation
    assert simulate_step(10, 850.001, CL, SIM).sla_violation


def test_util_exactly_at_over_threshold_is_not_over_provisioned():
    assert not simulate_step(10, 300.0, CL, SIM).over_provisioned
    assert simulate_step(10, 299.9, CL, SIM).over_provisioned


def test_demand_equal_capacity_drops_nothing():
    o = simulate_step(4, 400.0, CL, SIM)
    assert o.dropped == 0.0 and not o.under_provisioned and o.sla_violation


def test_zero_demand():
    o = simulate_step(1, 0.0, CL, SIM)
    assert o.cpu_util == 0.0 and o.served == 0.0 and o.dropped == 0.0
    assert not o.sla_violation
    assert not o.over_provisioned          # at min_servers: cannot scale down further
    assert simulate_step(3, 0.0, CL, SIM).over_provisioned


def test_cost_uses_price():
    o = simulate_step(7, 100.0, CL, SimulatorConfig(price_per_server_step=0.5))
    assert o.cost == pytest.approx(3.5)


@pytest.mark.parametrize("bad_d", [-1.0, math.nan, math.inf, None, "5", True])
def test_invalid_demand_raises(bad_d):
    with pytest.raises(ValueError):
        simulate_step(5, bad_d, CL, SIM)


def test_as_dict_has_required_fields():
    keys = set(simulate_step(3, 120.0, CL, SIM).as_dict())
    assert {"servers", "capacity", "cpu_util", "served", "dropped", "sla_violation",
            "over_provisioned", "under_provisioned", "cost"} <= keys


# ----------------------------------------------------------------- required_servers
@pytest.mark.parametrize("d,expected", [(0.0, 1), (50.0, 1), (85.0, 1), (85.01, 2),
                                        (850.0, 10), (851.0, 11), (1615.0, 19),
                                        (1700.0, 20), (5000.0, 20)])
def test_required_servers(d, expected):
    assert required_servers(d, CL) == expected


def test_required_servers_never_violates_when_unclipped():
    rng = np.random.default_rng(0)
    for d in rng.uniform(0, CL.max_feasible_demand, 2000):
        n = required_servers(d, CL)
        o = simulate_step(n, d, CL, SIM)
        assert not o.sla_violation
        assert n == CL.min_servers or simulate_step(n - 1, d, CL, SIM).sla_violation  # minimal


# ----------------------------------------------------------------- timing
def test_transition_serves_next_demand_with_new_count():
    new_n, o = transition(10, ACTION_UP, 1000.0, CL, SIM)
    assert new_n == 11 and o.servers == 11
    assert o.cpu_util == pytest.approx(1000.0 / 1100.0)
    new_n, o = transition(1, ACTION_DOWN, 50.0, CL, SIM)
    assert new_n == 1 and o.servers == 1


# ----------------------------------------------------------------- config
def test_simulator_config_validation():
    with pytest.raises(ValueError):
        SimulatorConfig(over_util=-0.1)
    with pytest.raises(ValueError):
        SimulatorConfig(over_util=1.0)
    with pytest.raises(ValueError):
        SimulatorConfig(price_per_server_step=-1)
    with pytest.raises(ValueError):
        SimulatorConfig.from_dict({"over_utl": 0.3})
    with pytest.raises(ValueError):
        simulate_step(5, 100.0, CL, SimulatorConfig(over_util=0.9))  # >= sla_util


def test_yaml_simulator_section_matches_defaults():
    assert load_simulator_config() == SimulatorConfig()


def test_yaml_unknown_top_level_section_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("simulator: {over_util: 0.3}\nsimulatr: {}\n")
    with pytest.raises(ValueError):
        load_simulator_config(p)


# ----------------------------------------------------------------- integration with workloads
CLUSTERS = [CL, ClusterConfig(min_servers=2, max_servers=40, server_capacity=50.0, sla_util=0.8)]


@pytest.mark.parametrize("cluster", CLUSTERS, ids=["default", "alt"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_oracle_policy_has_zero_violations(scenario, cluster):
    """Clairvoyant oracle (ceil(d / (sla_util*C)) servers) is never in SLA violation,
    never drops demand and is never over-provisioned: feasibility holds end to end."""
    assert SIM.over_util < cluster.sla_util / 2   # premise of the over-provisioning claim
    for seed in range(20):
        demand = generate_workload(scenario, 576, seed, cluster=cluster)
        for d in demand:
            n = required_servers(d, cluster)
            assert n <= cluster.max_servers
            o = simulate_step(n, d, cluster, SIM)
            assert not o.sla_violation and not o.under_provisioned and not o.over_provisioned
