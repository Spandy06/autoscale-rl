"""Tests for the tabular Q-Learning agent (Module 6)."""

import json
from pathlib import Path

import numpy as np
import pytest

from autoscale_rl.agents import GREEDY_PREFERENCE, QLearningAgent, QLearningConfig, linear_epsilon
from autoscale_rl.config import ClusterConfig, ProjectConfig, load_config
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig
from autoscale_rl.evaluation import evaluate, rollout
from autoscale_rl.observation import ObservationConfig
from autoscale_rl.policies.base import BasePolicy, Policy
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP
from autoscale_rl.workloads import eval_seeds


def agent(**kw):
    return QLearningAgent(cfg=QLearningConfig(**kw), seed=0)


# ----------------------------------------------------------------- update rule
def test_update_rule_hand_example():
    ag = agent(alpha=0.5, gamma=0.9)
    ag.q[1] = [-2.0, -1.0, -3.0]
    # target = -1 + 0.9 * max(-2, -1, -3) = -1.9;  td = -1.9 - 0;  Q <- 0 + 0.5 * -1.9 = -0.95
    td = ag.update(0, ACTION_HOLD, -1.0, 1, terminated=False)
    assert td == pytest.approx(-1.9) and ag.q[0, ACTION_HOLD] == pytest.approx(-0.95)
    # second update of the same pair: target -1.9, td = -1.9 + 0.95 = -0.95, Q = -0.95 - 0.475
    td = ag.update(0, ACTION_HOLD, -1.0, 1, terminated=False)
    assert td == pytest.approx(-0.95) and ag.q[0, ACTION_HOLD] == pytest.approx(-1.425)
    assert ag.visits[0, ACTION_HOLD] == 2 and ag.visits.sum() == 2
    assert np.all(ag.q[1] == [-2.0, -1.0, -3.0])          # only (s, a) changes


def test_terminated_drops_bootstrap_but_truncation_does_not():
    """Our env never terminates; the time limit is truncation, and the target still bootstraps."""
    ag = agent(alpha=1.0, gamma=0.9)
    ag.q[7] = [-10.0, -10.0, -10.0]
    ag.update(3, ACTION_UP, -0.5, 7, terminated=True)
    assert ag.q[3, ACTION_UP] == pytest.approx(-0.5)
    ag.update(4, ACTION_UP, -0.5, 7, terminated=False)       # what train() passes at truncation
    assert ag.q[4, ACTION_UP] == pytest.approx(-0.5 + 0.9 * -10.0)


def test_observe_uses_discretised_states_and_returns_abs_td():
    env = CloudAutoscalingEnv()
    ag = QLearningAgent.for_env(env, QLearningConfig(alpha=1.0, gamma=0.0))
    obs, _ = env.reset(options={"scenario": "steady", "workload_seed": eval_seeds(1)[0]})
    nobs, r, *_ = env.step(ACTION_HOLD)
    assert ag.observe(obs, ACTION_HOLD, r, nobs, False) == pytest.approx(abs(r))
    assert ag.q[ag.state(obs), ACTION_HOLD] == pytest.approx(r)


def test_invalid_action_in_update_raises():
    with pytest.raises(ValueError):
        agent().update(0, 3, -1.0, 0, False)


# ----------------------------------------------------------------- epsilon
def test_linear_epsilon_schedule():
    f = lambda ep: linear_epsilon(ep, 1000, 1.0, 0.05, 0.6)
    assert f(0) == 1.0 and f(600) == pytest.approx(0.05) and f(999) == pytest.approx(0.05)
    assert f(300) == pytest.approx(0.525)
    assert all(f(i) >= f(i + 1) for i in range(999))
    assert linear_epsilon(0, 1, 1.0, 0.1, 0.5) == 1.0
    with pytest.raises(ValueError):
        linear_epsilon(-1, 10, 1.0, 0.1, 0.5)


def test_begin_episode_sets_epsilon():
    ag = agent(epsilon_start=0.8, epsilon_end=0.2, epsilon_decay_fraction=0.5)
    ag.begin_episode(0, 100)
    assert ag.epsilon == pytest.approx(0.8)
    ag.begin_episode(25, 100)
    assert ag.epsilon == pytest.approx(0.5)
    ag.begin_episode(80, 100)
    assert ag.epsilon == pytest.approx(0.2)


def test_exploration_uses_own_rng_only():
    obs = np.array([0.6, 0.5, 0.3, 0.0, 0.0, 1.0], dtype=np.float32)
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    a1, a2 = agent(), agent()
    a1.epsilon = a2.epsilon = 1.0
    acts1 = [a1.explore_action(obs) for _ in range(300)]
    acts2 = [a2.explore_action(obs) for _ in range(300)]
    assert acts1 == acts2 and set(acts1) == {0, 1, 2}
    assert np.array_equal(np.random.get_state()[1], before)     # global RNG untouched
    a1.epsilon = 0.0
    a1.visits[a1.state(obs)] = 1
    a1.q[a1.state(obs)] = [-1.0, -2.0, -0.5]
    assert all(a1.explore_action(obs) == ACTION_UP for _ in range(20))


# ----------------------------------------------------------------- greedy action
def test_greedy_argmax_ties_and_untried_actions():
    ag = agent()
    assert GREEDY_PREFERENCE == (ACTION_HOLD, ACTION_UP, ACTION_DOWN)
    assert ag.greedy_action_for_state(0) == ACTION_HOLD                # never visited -> hold
    ag.visits[1] = 1
    ag.q[1] = [-1.0, -1.0, -1.0]
    assert ag.greedy_action_for_state(1) == ACTION_HOLD                # 3-way tie -> hold
    ag.q[1] = [-1.0, -2.0, -1.0]
    assert ag.greedy_action_for_state(1) == ACTION_UP                  # tie up/down -> up
    ag.q[1] = [-0.5, -2.0, -1.0]
    assert ag.greedy_action_for_state(1) == ACTION_DOWN                # clear argmax
    ag.visits[2] = [0, 1, 0]
    ag.q[2] = [0.0, -5.0, 0.0]                                         # untried actions keep q_init 0
    assert ag.greedy_action_for_state(2) == ACTION_HOLD                # untried skipped
    ag.visits[3] = [1, 0, 0]
    ag.q[3] = [-5.0, 0.0, 0.0]
    assert ag.greedy_action_for_state(3) == ACTION_DOWN


def test_greedy_policy_shape_and_act_consistency():
    ag = agent()
    ag.visits[:] = 1
    ag.q = np.random.default_rng(0).normal(size=ag.q.shape)
    pol = ag.greedy_policy()
    assert pol.shape == ag.discretizer.shape == (6, 20, 3, 1)
    obs = np.array([0.9, 0.35, 0.3, 0.05, 0.0, 1.0], dtype=np.float32)
    assert ag.act(obs) == pol[ag.discretizer.to_tuple(obs)] == int(np.argmax(ag.q[ag.state(obs)]))


def test_agent_is_a_policy_and_works_with_the_harness():
    env = CloudAutoscalingEnv()
    ag = QLearningAgent.for_env(env)
    assert isinstance(ag, Policy) and isinstance(ag, BasePolicy) and ag.start_servers("peak") is None
    res = evaluate(ag, env, ("low",), eval_seeds(2))
    assert len(res.episodes) == 2 and (res.episodes["policy"] == "q_learning").all()
    # untrained agent: every state unvisited -> hold all day
    tr = rollout(ag, env, "low", eval_seeds(1)[0])
    assert (tr["action"] == ACTION_HOLD).all()


def test_discretizer_matches_env_and_compatibility_check():
    obs_cfg = ObservationConfig(time_bins=4)
    env = CloudAutoscalingEnv(EnvConfig(observation=obs_cfg))
    ag = QLearningAgent.for_env(env)
    assert ag.n_states == 1440 and ag.q.shape == (1440, 3)
    ag.check_compatible(env)
    with pytest.raises(ValueError):
        QLearningAgent().check_compatible(env)
    small = QLearningAgent(cluster=ClusterConfig(max_servers=10))
    assert small.n_states == 6 * 10 * 3


# ----------------------------------------------------------------- persistence
def test_save_load_round_trip(tmp_path):
    ag = QLearningAgent(obs_cfg=ObservationConfig(time_bins=2), cfg=QLearningConfig(alpha=0.2, gamma=0.9),
                        seed=5, name="ql_test")
    rng = np.random.default_rng(1)
    ag.q = rng.normal(size=ag.q.shape)
    ag.visits = rng.integers(0, 4, size=ag.visits.shape)
    ag.epsilon, ag.episodes_trained = 0.123, 77
    ag.save(tmp_path / "a")
    b = QLearningAgent.load(tmp_path / "a")
    assert np.array_equal(b.q, ag.q) and np.array_equal(b.visits, ag.visits)
    assert (b.cfg, b.obs_cfg, b.cluster, b.seed, b.name) == (ag.cfg, ag.obs_cfg, ag.cluster, 5, "ql_test")
    assert b.epsilon == 0.123 and b.episodes_trained == 77
    assert np.array_equal(b.greedy_policy(), ag.greedy_policy())


def test_load_rejects_mismatched_files(tmp_path):
    ag = agent()
    d = ag.save(tmp_path / "a")
    meta = json.loads((d / "agent.json").read_text())
    meta["discretizer_shape"] = [6, 20, 3, 4]
    (d / "agent.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        QLearningAgent.load(d)
    meta["discretizer_shape"] = [6, 20, 3, 1]
    meta["format_version"] = 99
    (d / "agent.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        QLearningAgent.load(d)
    meta["format_version"] = 1
    (d / "agent.json").write_text(json.dumps(meta))
    np.savez(d / "q_table.npz", q=np.zeros((10, 3)), visits=np.zeros((10, 3)))
    with pytest.raises(ValueError):
        QLearningAgent.load(d)


# ----------------------------------------------------------------- config
def test_q_learning_config_defaults_and_yaml():
    c = QLearningConfig()
    assert (c.alpha, c.gamma, c.epsilon_start, c.epsilon_end, c.epsilon_decay_fraction, c.n_episodes, c.q_init) \
        == (0.1, 0.90, 1.0, 0.05, 0.6, 3000, 0.0)
    assert load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml").q_learning == c == ProjectConfig().q_learning
    assert QLearningConfig.from_dict(c.to_dict()) == c
    with pytest.raises(ValueError):
        QLearningConfig.from_dict({"alpah": 0.1})


@pytest.mark.parametrize("kw", [
    {"alpha": 0.0}, {"alpha": 1.5}, {"gamma": 1.0}, {"gamma": -0.1}, {"epsilon_start": 1.2},
    {"epsilon_end": 0.5, "epsilon_start": 0.4}, {"epsilon_end": -0.1}, {"epsilon_decay_fraction": 0.0},
    {"n_episodes": 0}, {"n_episodes": 2.5}, {"n_episodes": True}, {"q_init": float("nan")}, {"alpha": "0.1"},
])
def test_q_learning_config_invalid(kw):
    with pytest.raises(ValueError):
        QLearningConfig(**kw)
