"""Tests for the DQN agent and its config section (Module 7)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from autoscale_rl.agents import DQNAgent, DQNConfig, QNetwork, ReplayBuffer
from autoscale_rl.config import PROJECT_SECTIONS, ClusterConfig, ProjectConfig, WorkloadConfig, config_from_dict, load_config
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig
from autoscale_rl.evaluation import evaluate, rollout
from autoscale_rl.observation import OBS_DIM, ObservationConfig
from autoscale_rl.policies.base import BasePolicy, Policy
from autoscale_rl.policies.baselines import RandomPolicy
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP
from autoscale_rl.training import train, validation_seeds
from autoscale_rl.workloads import SCENARIOS, eval_seeds

ROOT = Path(__file__).resolve().parents[1]
SHORT = WorkloadConfig(episode_length=48)
OBS = np.array([0.6, 0.5, 0.3, 0.0, 0.0, 1.0], dtype=np.float32)


def short_env(**kw):
    return CloudAutoscalingEnv(EnvConfig(**kw), workload=SHORT)


def small_cfg(**kw):
    base = dict(hidden_sizes=(16, 16), batch_size=8, buffer_size=500, learning_starts=16, train_every=2,
                target_update_every=10)
    base.update(kw)
    return DQNConfig(**base)


class ConstQ(torch.nn.Module):
    """Stand-in target network returning fixed Q-values for every input."""

    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


# ----------------------------------------------------------------- network and buffer
def test_network_shapes_and_parameter_count():
    net = QNetwork(OBS_DIM, 3, (32, 16))
    assert net(torch.zeros(5, OBS_DIM)).shape == (5, 3)
    ag = DQNAgent()
    assert ag.n_parameters == (6 * 64 + 64) + (64 * 64 + 64) + (64 * 3 + 3) == 4803
    assert ag.q_values(OBS).shape == (3,)


def test_replay_buffer_fifo_and_sampling():
    buf = ReplayBuffer(3)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        buf.sample(2, rng)
    for i in range(5):
        buf.push(np.full(OBS_DIM, i, np.float32), i % 3, -float(i), np.full(OBS_DIM, i + 1, np.float32), i == 4)
    assert len(buf) == 3
    assert sorted(buf.obs[:, 0].tolist()) == [2.0, 3.0, 4.0]          # oldest two overwritten
    o, a, r, no, d = buf.sample(200, rng)
    assert set(o[:, 0].tolist()) == {2.0, 3.0, 4.0}                    # every stored item, nothing else
    assert np.all(no[:, 0] == o[:, 0] + 1) and np.all(r == -o[:, 0])   # rows stay aligned
    assert np.all(d == (o[:, 0] == 4)) and o.dtype == np.float32 and a.dtype == np.int64


# ----------------------------------------------------------------- TD target and learning
def test_td_target_terminated_drops_bootstrap_truncation_does_not():
    ag = DQNAgent(cfg=DQNConfig(gamma=0.9))
    ag.target_net = ConstQ([-10.0, -4.0, -7.0])
    r = torch.tensor([-0.5, -0.5])
    nxt = torch.zeros(2, OBS_DIM)
    t = ag.td_target(r, nxt, torch.tensor([1.0, 0.0]))
    assert t.tolist() == pytest.approx([-0.5, -0.5 + 0.9 * -4.0])       # max over actions = -4


def test_learn_step_moves_chosen_action_towards_target():
    ag = DQNAgent(cfg=small_cfg(gamma=0.0, lr=0.01, batch_size=4, buffer_size=4))
    for _ in range(4):
        ag.buffer.push(OBS, ACTION_UP, -0.7, OBS, False)
    before = ag.q_values(OBS)
    for _ in range(300):
        ag.learn_step()
    after = ag.q_values(OBS)
    assert after[ACTION_UP] == pytest.approx(-0.7, abs=0.02)            # gamma 0: target = r
    assert abs(after[ACTION_UP] - (-0.7)) < abs(before[ACTION_UP] - (-0.7))
    assert ag.grad_steps == 300 and ag.last_abs_td < 0.02


def test_target_network_hard_sync():
    ag = DQNAgent(cfg=small_cfg(target_update_every=3, batch_size=2, lr=0.05))
    for _ in range(4):
        ag.buffer.push(OBS, ACTION_DOWN, -1.0, OBS, False)
    same = lambda: all(torch.equal(a, b) for a, b in zip(ag.q_net.state_dict().values(),  # noqa: E731
                                                           ag.target_net.state_dict().values()))
    assert same()
    ag.learn_step(); ag.learn_step()
    assert not same()                                                   # online moved, target frozen
    ag.learn_step()
    assert same() and ag.grad_steps == 3                                # copied after 3 gradient steps
    assert not any(p.requires_grad for p in ag.target_net.parameters())


def test_learning_schedule_warmup_and_train_every():
    ag = DQNAgent(cfg=small_cfg(learning_starts=10, train_every=4, batch_size=2))
    for i in range(1, 21):
        ag.observe(OBS, ACTION_HOLD, -0.5, OBS, False)
        if i == 11:
            assert ag.grad_steps == 0 and ag.last_abs_td == 0.0         # nothing before step 12
    assert ag.grad_steps == 3 and ag.env_steps == 20                    # steps 12, 16, 20
    assert ag.last_abs_td > 0
    with pytest.raises(ValueError):
        ag.observe(OBS, 3, -0.5, OBS, False)


# ----------------------------------------------------------------- acting and randomness
def test_greedy_action_and_tie_break():
    ag = DQNAgent()
    last = ag.q_net.net[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(torch.tensor([0.0, 0.0, 0.0]))
    assert ag.act(OBS) == ACTION_HOLD                                    # 3-way tie -> hold
    with torch.no_grad():
        last.bias.copy_(torch.tensor([-1.0, -2.0, -1.0]))
    assert ag.act(OBS) == ACTION_UP                                      # tie up/down -> up
    with torch.no_grad():
        last.bias.copy_(torch.tensor([-0.5, -2.0, -1.0]))
    assert ag.act(OBS) == ACTION_DOWN
    ag.epsilon = 0.0
    assert all(ag.explore_action(OBS) == ACTION_DOWN for _ in range(20))


def test_epsilon_schedule_and_logging():
    ag = DQNAgent(cfg=DQNConfig(epsilon_start=0.8, epsilon_end=0.2, epsilon_decay_fraction=0.5))
    ag.begin_episode(25, 100)
    assert ag.epsilon == pytest.approx(0.5)
    env = short_env()
    res = train(DQNAgent.for_env(env, small_cfg(epsilon_end=0.1, epsilon_decay_fraction=0.5)), env, 10, seed=1,
                val_seeds=[])
    assert res.history["epsilon"].tolist() == pytest.approx([1.0, 0.82, 0.64, 0.46, 0.28, 0.1, 0.1, 0.1, 0.1, 0.1])


def test_seeded_init_and_exploration_leave_global_rngs_untouched():
    np.random.seed(5)
    torch.manual_seed(5)
    np_state, t_state = np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    a, b, c = DQNAgent(seed=3), DQNAgent(seed=3), DQNAgent(seed=4)
    assert all(torch.equal(x, y) for x, y in zip(a.q_net.state_dict().values(), b.q_net.state_dict().values()))
    assert not torch.equal(a.q_net.net[0].weight, c.q_net.net[0].weight)
    a.epsilon = b.epsilon = 1.0
    acts_a = [a.explore_action(OBS) for _ in range(300)]
    assert acts_a == [b.explore_action(OBS) for _ in range(300)] and set(acts_a) == {0, 1, 2}
    assert np.array_equal(np.random.get_state()[1], np_state)
    assert torch.equal(torch.get_rng_state(), t_state)


# ----------------------------------------------------------------- with the training loop
def test_training_reproducible_seed_dependent_and_terminated_never_stored():
    def run(seed):
        env = short_env()
        return train(DQNAgent.for_env(env, small_cfg(), seed=seed), env, 6, seed=seed, val_seeds=[])
    a, b, c = run(2), run(2), run(3)
    pd.testing.assert_frame_equal(a.history, b.history)
    assert all(torch.equal(x, y) for x, y in zip(a.agent.q_net.state_dict().values(),
                                                  b.agent.q_net.state_dict().values()))
    assert not torch.equal(a.agent.q_net.net[0].weight, c.agent.q_net.net[0].weight)
    assert a.agent.env_steps == 6 * 48 and len(a.agent.buffer) == 6 * 48 and a.agent.episodes_trained == 6
    assert a.agent.buffer.terminated.sum() == 0                        # time limit is truncation only
    assert (a.history["mean_abs_td"].iloc[1:] > 0).all()


def test_validation_does_not_change_dqn_training():
    env1, env2 = short_env(), short_env()
    a = train(DQNAgent.for_env(env1, small_cfg()), env1, 6, seed=0, val_seeds=[])
    b = train(DQNAgent.for_env(env2, small_cfg()), env2, 6, seed=0, eval_every=2, val_seeds=validation_seeds(1),
              val_scenarios=("low", "spike"))
    pd.testing.assert_frame_equal(a.history, b.history)
    assert sorted(b.validation["episode"].unique()) == [0, 2, 4, 6]


def test_is_a_policy_and_runs_in_the_harness():
    env = CloudAutoscalingEnv()
    ag = DQNAgent.for_env(env)
    assert isinstance(ag, Policy) and isinstance(ag, BasePolicy) and ag.start_servers("peak") is None
    res = evaluate(ag, env, ("low", "spike"), eval_seeds(2))
    assert len(res.episodes) == 4 and (res.episodes["policy"] == "dqn").all()
    tr1, tr2 = rollout(ag, env, "peak", eval_seeds(1)[0]), rollout(ag, env, "peak", eval_seeds(1)[0])
    pd.testing.assert_frame_equal(tr1, tr2)                            # greedy policy is deterministic


def test_compatibility_check():
    env = CloudAutoscalingEnv(EnvConfig(observation=ObservationConfig(util_clip=3.0)))
    DQNAgent.for_env(env).check_compatible(env)
    with pytest.raises(ValueError):
        DQNAgent().check_compatible(env)
    with pytest.raises(ValueError):
        train(DQNAgent(cluster=ClusterConfig(max_servers=10)), CloudAutoscalingEnv(), 1, seed=0, val_seeds=[])


def test_learning_clearly_beats_random_and_untrained():
    """Fast version of the learning criterion: 120 episodes on the full-length default env."""
    env = CloudAutoscalingEnv()
    torch.set_num_threads(1)
    res = train(DQNAgent.for_env(env, DQNConfig(n_episodes=120), seed=0), env, 120, seed=0, eval_every=0,
                val_seeds=validation_seeds(1))
    v = res.validation[res.validation.scenario == "all"].set_index("episode")["return_env_mean"]
    rnd = evaluate(RandomPolicy(0), env, SCENARIOS, validation_seeds(1)).episodes["return_env"].mean()
    assert v.loc[120] > v.loc[0] + 30
    assert v.loc[120] > rnd + 50


# ----------------------------------------------------------------- persistence
def test_save_load_round_trip(tmp_path):
    env = short_env()
    ag = train(DQNAgent.for_env(env, small_cfg(lr=0.01), seed=7, name="dqn_t"), env, 3, seed=7, val_seeds=[]).agent
    ag.save(tmp_path / "a")
    b = DQNAgent.load(tmp_path / "a")
    assert (b.cfg, b.obs_cfg, b.cluster, b.seed, b.name) == (ag.cfg, ag.obs_cfg, ag.cluster, 7, "dqn_t")
    assert (b.episodes_trained, b.env_steps, b.grad_steps, b.epsilon) == (3, 144, ag.grad_steps, ag.epsilon)
    rng = np.random.default_rng(0)
    for _ in range(50):
        o = rng.uniform(0, 1, OBS_DIM).astype(np.float32)
        assert np.array_equal(b.q_values(o), ag.q_values(o)) and b.act(o) == ag.act(o)
    assert all(torch.equal(x, y) for x, y in zip(b.target_net.state_dict().values(), b.q_net.state_dict().values()))


def test_load_rejects_mismatched_files(tmp_path):
    d = DQNAgent(cfg=small_cfg()).save(tmp_path / "a")
    meta = json.loads((d / "agent.json").read_text())
    for key, bad in (("format_version", 99), ("agent", "QLearningAgent"), ("obs_dim", 5)):
        m = dict(meta, **{key: bad})
        (d / "agent.json").write_text(json.dumps(m))
        with pytest.raises(ValueError):
            DQNAgent.load(d)
    m = dict(meta)
    m["dqn"] = dict(meta["dqn"], hidden_sizes=[32, 32])                # weights are 16x16
    (d / "agent.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        DQNAgent.load(d)


# ----------------------------------------------------------------- config
def test_dqn_config_defaults_equal_yaml_and_round_trip(tmp_path):
    c = DQNConfig()
    assert (c.hidden_sizes, c.lr, c.gamma, c.batch_size, c.buffer_size, c.learning_starts, c.train_every,
            c.target_update_every, c.loss, c.grad_clip, c.epsilon_start, c.epsilon_end, c.epsilon_decay_fraction,
            c.n_episodes) == ((64, 64), 3e-4, 0.90, 64, 50_000, 1_000, 4, 250, "huber", 10.0, 1.0, 0.05, 0.5, 600)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.dqn == c and cfg == ProjectConfig()
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert tuple(raw) == PROJECT_SECTIONS and PROJECT_SECTIONS[-1] == "dqn"
    assert DQNConfig.from_dict(c.to_dict()) == c
    c2 = config_from_dict({"dqn": {"hidden_sizes": [32], "lr": 3e-4, "loss": "mse"}})
    p = tmp_path / "rt.yaml"
    p.write_text(yaml.safe_dump(c2.to_dict()))
    assert load_config(p) == c2 and c2.dqn.hidden_sizes == (32,)


@pytest.mark.parametrize("kw", [
    {"hidden_sizes": ()}, {"hidden_sizes": (64, 0)}, {"hidden_sizes": (64.5,)}, {"lr": 0.0}, {"lr": -1e-3},
    {"gamma": 1.0}, {"batch_size": 0}, {"buffer_size": 10, "batch_size": 64}, {"learning_starts": -1},
    {"train_every": 0}, {"target_update_every": 0}, {"loss": "l1"}, {"grad_clip": -1.0},
    {"epsilon_end": 0.5, "epsilon_start": 0.4}, {"epsilon_decay_fraction": 0.0}, {"n_episodes": 0},
    {"n_episodes": True}, {"lr": "0.001"},
])
def test_dqn_config_invalid(kw):
    with pytest.raises(ValueError):
        DQNConfig(**kw)


@pytest.mark.parametrize("text", ["dqn:\n  lrr: 0.001\n", "dqn:\n  hidden_sizes: 64\n", "dqn:\n  gamma: 1.5\n",
                                  "dqn: [1, 2]\n"])
def test_bad_dqn_yaml_raises(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_config(p)


def test_torch_is_imported_only_when_the_dqn_agent_is_used():
    code = ("import sys; from autoscale_rl.config import load_config; import autoscale_rl.agents as A; "
            f"c = load_config(r'{ROOT / 'configs' / 'default.yaml'}'); assert c.dqn.n_episodes > 0; "
            "A.QLearningAgent(); assert 'torch' not in sys.modules; "
            "A.DQNAgent; assert 'torch' in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
