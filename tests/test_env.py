"""Tests for autoscale_rl.env (Module 4)."""

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from autoscale_rl.config import ClusterConfig, WorkloadConfig
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig, load_env_config, make_env
from autoscale_rl.observation import Discretizer
from autoscale_rl.reward import REWARD_PRESETS, compute_reward
from autoscale_rl.simulator import (
    ACTION_DOWN, ACTION_HOLD, ACTION_UP, SimulatorConfig, apply_action, required_servers, simulate_step,
)
from autoscale_rl.workloads import SCENARIOS, eval_seeds, generate_workload

CL = ClusterConfig()
T = WorkloadConfig().episode_length
D_MAX = CL.max_feasible_demand


def track_action(obs):
    """Reference rule using only the observation: move one server towards required(d_t)."""
    d = float(obs[2]) * D_MAX
    n = int(round(float(obs[1]) * CL.max_servers))
    target = required_servers(d, CL)
    return ACTION_UP if target > n else ACTION_DOWN if target < n else ACTION_HOLD


def rollout(env, policy, **reset_kw):
    obs, info = env.reset(**reset_kw)
    out = [(obs, None, None, info)]
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        out.append((obs, r, (term, trunc), info))
        done = term or trunc
    return out


# ----------------------------------------------------------------- API compliance
def test_gymnasium_check_env():
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # any checker warning fails the test
        check_env(CloudAutoscalingEnv(), skip_render_check=True)


def test_spaces():
    env = CloudAutoscalingEnv()
    assert env.action_space.n == 3
    assert env.observation_space.shape == (6,) and env.observation_space.dtype == np.float32


# ----------------------------------------------------------------- episodes
def test_episode_has_exactly_T_steps_and_truncates():
    env = CloudAutoscalingEnv()
    traj = rollout(env, lambda o: env.action_space.sample(), seed=3)
    steps = traj[1:]
    assert len(steps) == T == env.horizon
    assert all(term is False for _, _, (term, _), _ in steps)
    assert [trunc for _, _, (_, trunc), _ in steps] == [False] * (T - 1) + [True]
    with pytest.raises(RuntimeError):
        env.step(ACTION_HOLD)


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        CloudAutoscalingEnv().step(ACTION_HOLD)


def test_reset_seed_determinism_and_global_rng_untouched():
    env = CloudAutoscalingEnv()
    state = np.random.get_state()[1].copy()
    o1, i1 = env.reset(seed=11); d1 = env.demand_trace
    o2, i2 = env.reset(seed=11); d2 = env.demand_trace
    o3, i3 = env.reset(seed=12); d3 = env.demand_trace
    assert np.array_equal(d1, d2) and np.array_equal(o1, o2) and i1["workload_seed"] == i2["workload_seed"]
    assert not np.array_equal(d1, d3)
    assert np.array_equal(state, np.random.get_state()[1])
    assert len(d1) == T + 1


def test_same_seed_same_actions_same_episode():
    a = rollout(CloudAutoscalingEnv(), track_action, seed=5)
    b = rollout(CloudAutoscalingEnv(), track_action, seed=5)
    assert [x[1] for x in a] == [x[1] for x in b]
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))


def test_unseeded_resets_give_varied_scenarios():
    env = CloudAutoscalingEnv()
    env.reset(seed=0)
    seen = {env.reset()[1]["scenario"] for _ in range(100)}
    assert seen == set(SCENARIOS)


# ----------------------------------------------------------------- timing and Module 3 consistency
def test_timing_obs_uses_d_t_reward_uses_d_t_plus_1():
    env = CloudAutoscalingEnv()
    obs, info = env.reset(options={"scenario": "peak", "workload_seed": eval_seeds(1)[0]})
    d = env.demand_trace
    n = info["servers"]
    rng = np.random.default_rng(0)
    for t in range(T):
        assert obs[2] == pytest.approx(d[t] / D_MAX, abs=1e-6)                      # sees d_t
        assert obs[0] == pytest.approx(min(d[t] / (n * CL.server_capacity), 2.0), abs=1e-5)
        a = int(rng.integers(3))
        obs, r, _, _, info = env.step(a)
        n_new = apply_action(n, a, CL)
        o = simulate_step(n_new, d[t + 1], CL, SimulatorConfig())                    # serves d_{t+1}
        assert info["servers"] == n_new and info["prev_servers"] == n and info["t"] == t + 1
        assert info["outcome"] == o.as_dict()
        assert r == compute_reward(o, a, REWARD_PRESETS["balanced"])[0]
        n = n_new


def test_matches_check_simulator_track_rule():
    """Env rollout equals a manual Module 3 computation of the same reference controller."""
    for sc in SCENARIOS:
        env = CloudAutoscalingEnv()
        traj = rollout(env, track_action, options={"scenario": sc, "workload_seed": 0})
        d = generate_workload(sc, T + 1, 0)
        n, total = required_servers(d[0], CL), 0.0
        for t in range(T):
            target = required_servers(d[t], CL)
            a = ACTION_UP if target > n else ACTION_DOWN if target < n else ACTION_HOLD
            n = apply_action(n, a, CL)
            total += compute_reward(simulate_step(n, d[t + 1], CL), a)[0]
        assert sum(x[1] for x in traj[1:]) == pytest.approx(total)


# ----------------------------------------------------------------- reset options
def test_eval_trace_option():
    env = CloudAutoscalingEnv()
    seed = eval_seeds(2)[1]
    _, info = env.reset(seed=999, options={"scenario": "spike", "workload_seed": seed})
    assert info["scenario"] == "spike" and info["workload_seed"] == seed
    assert np.array_equal(env.demand_trace, generate_workload("spike", T + 1, seed))


def test_custom_demand_option():
    env = CloudAutoscalingEnv()
    obs, info = env.reset(options={"demand": [100.0, 200.0, 300.0]})
    assert env.horizon == 2 and info["scenario"] == "custom" and info["workload_seed"] is None
    _, _, _, trunc, _ = env.step(ACTION_HOLD)
    assert not trunc
    assert env.step(ACTION_HOLD)[3]


@pytest.mark.parametrize("bad", [{"demand": [1.0]}, {"demand": [1.0, -2.0]}, {"demand": [[1, 2]]},
                                 {"scenario": "spike"}, {"workload_seed": 3}, {"foo": 1},
                                 {"initial_servers": 0}, {"initial_servers": "half"}])
def test_invalid_reset_options(bad):
    with pytest.raises(ValueError):
        CloudAutoscalingEnv().reset(options=bad)


@pytest.mark.parametrize("mode,expected", [("min", 1), ("max", 20), (7, 7)])
def test_initial_servers_modes(mode, expected):
    env = CloudAutoscalingEnv(EnvConfig(initial_servers=mode))
    assert env.reset(seed=0)[1]["servers"] == expected
    assert CloudAutoscalingEnv().reset(seed=0, options={"initial_servers": mode})[1]["servers"] == expected


def test_initial_servers_required_default():
    env = CloudAutoscalingEnv()
    _, info = env.reset(seed=4)
    assert info["servers"] == required_servers(env.demand_trace[0], CL)
    assert not info["outcome"]["sla_violation"]


def test_exclude_scenarios_never_sampled():
    env = CloudAutoscalingEnv(EnvConfig(exclude_scenarios=("spike",)))
    env.reset(seed=0)
    seen = {env.reset()[1]["scenario"] for _ in range(200)}
    assert seen == set(SCENARIOS) - {"spike"}
    # held-out scenario still available explicitly for evaluation
    assert env.reset(options={"scenario": "spike", "workload_seed": eval_seeds(1)[0]})[1]["scenario"] == "spike"


# ----------------------------------------------------------------- step behaviour
@pytest.mark.parametrize("bad", [3, -1, 1.5, True, None, "up"])
def test_invalid_action_raises(bad):
    env = CloudAutoscalingEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(bad)


def test_numpy_action_accepted():
    env = CloudAutoscalingEnv()
    env.reset(seed=0)
    env.step(np.int64(2))
    env.step(env.action_space.sample())


def test_info_contents_and_scaled_flag():
    env = CloudAutoscalingEnv()
    env.reset(seed=0, options={"initial_servers": 20})
    _, r, _, _, info = env.step(ACTION_UP)               # clipped at max
    assert {"t", "scenario", "workload_seed", "servers", "demand", "action", "action_name",
            "prev_servers", "scaled", "outcome", "reward_terms"} <= set(info)
    assert info["scaled"] is False and info["servers"] == 20
    assert info["reward_terms"]["change"] == -0.05      # futile request still charged (Module 3 rule)
    assert info["reward_terms"]["total"] == r
    _, _, _, _, info = env.step(ACTION_DOWN)
    assert info["scaled"] is True and info["servers"] == 19


def test_observations_in_space_all_scenarios():
    env = CloudAutoscalingEnv()
    rng = np.random.default_rng(0)
    for sc in SCENARIOS:
        traj = rollout(env, lambda o: int(rng.integers(3)), options={"scenario": sc, "workload_seed": 1})
        assert all(env.observation_space.contains(x[0]) for x in traj)
        assert all(x[1] <= 0.0 for x in traj[1:])


def test_reward_preset_changes_reward_not_dynamics():
    trajs = {}
    for p in REWARD_PRESETS:
        env = CloudAutoscalingEnv(EnvConfig(reward_preset=p))
        trajs[p] = rollout(env, track_action, options={"scenario": "spike", "workload_seed": 2})
    c, b, s = (trajs[k] for k in ("cost_focused", "balanced", "sla_focused"))
    assert [x[3]["servers"] for x in c] == [x[3]["servers"] for x in s]
    assert sum(x[1] for x in c[1:]) > sum(x[1] for x in b[1:]) > sum(x[1] for x in s[1:])


def test_discretizer_on_env_obs_matches_outcome():
    env = CloudAutoscalingEnv()
    disc = Discretizer(env.cluster, env.obs_cfg)
    rng = np.random.default_rng(3)
    traj = rollout(env, lambda o: int(rng.integers(3)), seed=8)
    for obs, _, _, info in traj[1:]:
        ub, ni, _, _ = disc.to_tuple(obs)
        assert ni + CL.min_servers == info["servers"]
        assert (ub >= 4) == info["outcome"]["sla_violation"] or abs(info["outcome"]["cpu_util"] - 0.85) < 1e-5


# ----------------------------------------------------------------- config
def test_env_config_validation():
    for kw in [{"reward_preset": "aggressive"}, {"initial_servers": "half"}, {"initial_servers": True},
               {"exclude_scenarios": ("spikes",)}, {"exclude_scenarios": tuple(SCENARIOS)}]:
        with pytest.raises(ValueError):
            EnvConfig(**kw)
    with pytest.raises(ValueError):
        CloudAutoscalingEnv(EnvConfig(initial_servers=25))
    with pytest.raises(ValueError):
        EnvConfig.from_dict({"reward_presets": "balanced"})


def test_yaml_env_section_and_make_env(tmp_path):
    assert load_env_config() == EnvConfig()
    assert EnvConfig.from_dict(EnvConfig().to_dict()) == EnvConfig()
    env = make_env("sla_focused", exclude_scenarios=["spike"])
    assert env.reward_cfg == REWARD_PRESETS["sla_focused"] and env.cfg.exclude_scenarios == ("spike",)
    p = tmp_path / "c.yaml"
    p.write_text("env: {reward_preset: cost_focused, initial_servers: 5, observation: {time_bins: 4}}\n")
    env = make_env(config_path=p)
    assert env.reward_cfg == REWARD_PRESETS["cost_focused"] and env.obs_cfg.time_bins == 4
    p.write_text("env: {reward_preset: balanced, bogus: 1}\n")
    with pytest.raises(ValueError):
        load_env_config(p)
