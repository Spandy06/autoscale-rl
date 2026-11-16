"""Tests for autoscale_rl.policies (Module 5): interface and baselines."""

import numpy as np
import pytest

from autoscale_rl.config import ClusterConfig, ProjectConfig, WorkloadConfig, config_from_dict
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig
from autoscale_rl.evaluation import episode_metrics, rollout
from autoscale_rl.observation import ObservationConfig, build_observation
from autoscale_rl.policies import (
    BaselineConfig,
    BasePolicy,
    CPUThresholdPolicy,
    Policy,
    RandomPolicy,
    StaticPolicy,
    fit_static_by_scenario,
    fit_static_servers,
    make_baselines,
    servers_from_obs,
)
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, required_servers
from autoscale_rl.workloads import SCENARIOS, eval_seeds, generate_workload

CL = ClusterConfig()
WL = WorkloadConfig()
OC = ObservationConfig()
T = WL.episode_length
SEED = eval_seeds(1)[0]


def obs_for(n, util):
    """Observation with n servers at the given utilisation."""
    return build_observation(n, util * n * CL.server_capacity, None, 0, CL, WL, OC)


# ----------------------------------------------------------------- interface
def test_all_baselines_satisfy_the_policy_protocol():
    for p in make_baselines(ProjectConfig()).values():
        assert isinstance(p, Policy) and isinstance(p, BasePolicy)
        p.reset({"scenario": "low", "workload_seed": SEED})      # harness calls reset(info) first
        assert p.act(obs_for(5, 0.5), None) in (0, 1, 2)       # act needs only obs after reset


def test_servers_from_obs_exact():
    for n in range(1, 21):
        assert servers_from_obs(obs_for(n, 0.5), CL) == n


# ----------------------------------------------------------------- CPU threshold
@pytest.mark.parametrize("n,util,expected", [
    (5, 0.80, ACTION_UP), (5, 0.20, ACTION_DOWN), (5, 0.50, ACTION_HOLD),
    (5, 0.75, ACTION_HOLD), (5, 0.35, ACTION_HOLD),            # thresholds themselves: hold
    (5, 0.7501, ACTION_UP), (5, 0.3499, ACTION_DOWN),
    (20, 0.95, ACTION_HOLD), (1, 0.10, ACTION_HOLD),           # never requests a clipped change
    (19, 0.95, ACTION_UP), (2, 0.10, ACTION_DOWN),
    (5, 1.80, ACTION_UP),                                      # overload (util clipped at 2 in obs)
])
def test_threshold_rule(n, util, expected):
    assert CPUThresholdPolicy(0.75, 0.35, CL).act(obs_for(n, util)) == expected


def test_threshold_scale_down_never_triggers_scale_up_at_same_demand():
    pol = CPUThresholdPolicy(0.75, 0.35, CL)
    for n in range(2, 21):
        d = 0.349 * n * CL.server_capacity                     # just below the down threshold
        assert pol.act(build_observation(n, d, None, 0, CL, WL, OC)) == ACTION_DOWN
        assert pol.act(build_observation(n - 1, d, None, 0, CL, WL, OC)) != ACTION_UP


def test_threshold_in_env_never_makes_futile_requests():
    env = CloudAutoscalingEnv()
    pol = CPUThresholdPolicy(cluster=CL)
    for sc in SCENARIOS:
        m = episode_metrics(rollout(pol, env, sc, SEED))
        assert m["futile_requests"] == 0 and m["n_steps"] == T


@pytest.mark.parametrize("up,down", [(0.3, 0.35), (0.5, 0.5), (0.8, 0.0), (0.8, -0.1)])
def test_threshold_invalid(up, down):
    with pytest.raises(ValueError):
        CPUThresholdPolicy(up, down)


# ----------------------------------------------------------------- static
def test_static_starts_at_size_and_holds_all_day():
    env = CloudAutoscalingEnv()
    for sc in SCENARIOS:
        tr = rollout(StaticPolicy(13, CL), env, sc, SEED)
        assert (tr["servers"] == 13).all() and (tr["action"] == ACTION_HOLD).all()


def test_static_per_scenario_sizes():
    pol = StaticPolicy({"steady": 9, "low": 3}, CL)
    env = CloudAutoscalingEnv()
    assert (rollout(pol, env, "low", SEED)["servers"] == 3).all()
    assert (rollout(pol, env, "steady", SEED)["servers"] == 9).all()
    with pytest.raises(ValueError):
        pol.start_servers("spike")


def test_static_moves_one_step_towards_size_if_started_elsewhere():
    tr = rollout(StaticPolicy(10, CL), CloudAutoscalingEnv(), "steady", SEED, initial_servers=6)
    assert tr["servers"].tolist()[:5] == [7, 8, 9, 10, 10] and (tr["servers"].iloc[4:] == 10).all()


@pytest.mark.parametrize("bad", [0, 21, 5.0, True, "max"])
def test_static_invalid_size(bad):
    with pytest.raises(ValueError):
        StaticPolicy(bad, CL)


# ----------------------------------------------------------------- random
def test_random_policy_reproducible_per_episode_and_order_independent():
    env = CloudAutoscalingEnv()
    pol = RandomPolicy(seed=7)
    a1 = rollout(pol, env, "peak", SEED)["action"].tolist()
    rollout(pol, env, "low", SEED + 1)                         # another episode in between
    a2 = rollout(pol, env, "peak", SEED)["action"].tolist()
    a3 = rollout(RandomPolicy(seed=8), env, "peak", SEED)["action"].tolist()
    assert a1 == a2 and a1 != a3
    assert set(a1) == {0, 1, 2}


# ----------------------------------------------------------------- fitting static sizes
def test_fit_static_matches_manual_quantile_on_training_traces():
    req = [required_servers(d, CL) for k in range(3) for d in generate_workload("peak", T + 1, k)]
    assert fit_static_servers(0.95, ("peak",), 3) == int(np.quantile(req, 0.95, method="higher"))
    assert fit_static_servers(1.0, ("peak",), 3) == max(req)
    assert fit_static_servers(0.95, ("peak",), 3) in req


def test_fit_static_by_scenario_orders_scenarios_sensibly():
    sizes = fit_static_by_scenario(0.95, SCENARIOS, 5)
    assert set(sizes) == set(SCENARIOS)
    assert sizes["low"] == min(sizes.values()) and sizes["spike"] == max(sizes.values())
    assert all(CL.min_servers <= v <= CL.max_servers for v in sizes.values())


@pytest.mark.parametrize("kw", [{"quantile": 0.0}, {"quantile": 1.5}, {"n_seeds": 0}, {"scenarios": ()}])
def test_fit_static_invalid(kw):
    args = {"quantile": 0.95, "scenarios": ("low",), "n_seeds": 2, **kw}
    with pytest.raises(ValueError):
        fit_static_servers(**args)


# ----------------------------------------------------------------- baseline set from config
def test_make_baselines_from_default_config():
    pols = make_baselines(ProjectConfig())
    assert list(pols) == ["threshold", "static_p95", "static_max", "random"]
    th = pols["threshold"]
    assert (th.up, th.down) == (0.75, 0.35)
    assert pols["static_max"].sizes == 20
    assert pols["static_p95"].sizes == fit_static_by_scenario(0.95, SCENARIOS, 20)


def test_make_baselines_pooled_static_excludes_held_out_scenario():
    cfg = config_from_dict({"env": {"exclude_scenarios": ["spike"]}, "baselines": {"static_fit_seeds": 4}})
    pol = make_baselines(cfg, per_scenario_static=False)["static_p95"]
    rest = tuple(s for s in SCENARIOS if s != "spike")
    assert pol.sizes == fit_static_servers(0.95, rest, 4)


def test_make_baselines_honours_config_values():
    cfg = config_from_dict({"baselines": {"threshold_up": 0.8, "threshold_down": 0.3, "static_servers": 7,
                                          "static_quantile": 0.9, "static_fit_seeds": 3}})
    pols = make_baselines(cfg)
    assert (pols["threshold"].up, pols["threshold"].down) == (0.8, 0.3)
    assert "static_p90" in pols and pols["static_7"].sizes == 7


@pytest.mark.parametrize("kw", [{"threshold_down": 0.8}, {"static_quantile": 0}, {"static_servers": "half"},
                                {"static_servers": True}, {"static_fit_seeds": 0}, {"random_seed": -1},
                                {"threshold_up": "0.7"}])
def test_baseline_config_invalid(kw):
    with pytest.raises(ValueError):
        BaselineConfig(**kw)
    with pytest.raises(ValueError):
        BaselineConfig.from_dict({"thresholdup": 0.7})


def test_baselines_work_with_held_out_env_config():
    """Baselines are unaffected by exclude_scenarios (which only changes training resets)."""
    env = CloudAutoscalingEnv(EnvConfig(exclude_scenarios=("spike",)))
    tr = rollout(CPUThresholdPolicy(cluster=CL), env, "spike", SEED)
    assert len(tr) == T and (tr["scenario"] == "spike").all()
