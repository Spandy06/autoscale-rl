"""Tests for the training loop and training config (Module 6)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from autoscale_rl.agents import QLearningAgent, QLearningConfig
from autoscale_rl.config import PROJECT_SECTIONS, ProjectConfig, WorkloadConfig, config_from_dict, load_config
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig, env_from_config
from autoscale_rl.evaluation import evaluate
from autoscale_rl.observation import ObservationConfig
from autoscale_rl.policies.baselines import RandomPolicy
from autoscale_rl.training import (
    VALIDATION_SEED_OFFSET,
    TrainingConfig,
    train,
    validation_seeds,
)
from autoscale_rl.workloads import EVAL_SEED_BASE, SCENARIOS, eval_seeds

ROOT = Path(__file__).resolve().parents[1]
SHORT = WorkloadConfig(episode_length=48)


def short_env(**env_kw):
    return CloudAutoscalingEnv(EnvConfig(**env_kw), workload=SHORT)


def short_agent(env, seed=0, **kw):
    return QLearningAgent.for_env(env, QLearningConfig(**kw), seed=seed)


# ----------------------------------------------------------------- seeds
def test_validation_seeds_disjoint_from_training_and_test():
    v = validation_seeds(5)
    assert v == [EVAL_SEED_BASE + VALIDATION_SEED_OFFSET + i for i in range(5)]
    assert min(v) >= EVAL_SEED_BASE                                    # never a training seed
    assert not set(v) & set(eval_seeds(1000))                          # never a test seed
    assert validation_seeds(0) == []
    for bad in (-1, 2.0, True):
        with pytest.raises(ValueError):
            validation_seeds(bad)


# ----------------------------------------------------------------- loop
def test_history_columns_and_counts():
    env = short_env()
    res = train(short_agent(env), env, 12, seed=0, eval_every=5, val_seeds=validation_seeds(1),
                val_scenarios=("low", "peak"))
    h = res.history
    assert h["episode"].tolist() == list(range(1, 13)) and (h["steps"] == 48).all()
    for c in ("scenario", "workload_seed", "return", "epsilon", "sla_pct", "dropped_pct", "mean_servers",
              "scaling_actions", "mean_abs_td", "states_visited"):
        assert c in h
    assert (h["workload_seed"] < EVAL_SEED_BASE).all() and set(h["scenario"]) <= set(SCENARIOS)
    assert res.agent.episodes_trained == 12 and res.agent.visits.sum() == 12 * 48
    v = res.validation
    assert sorted(v["episode"].unique()) == [0, 5, 10, 12]               # before, every 5, last
    assert set(v["scenario"]) == {"low", "peak", "all"}
    assert (v[v.scenario == "all"]["episodes"] == 2).all()


def test_epsilon_logged_matches_schedule():
    env = short_env()
    res = train(short_agent(env, epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_fraction=0.5),
                env, 10, seed=1, val_seeds=[])
    assert res.history["epsilon"].tolist() == pytest.approx([1.0, 0.82, 0.64, 0.46, 0.28, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert res.validation.empty


def test_training_is_reproducible_and_seed_dependent():
    def run(seed):
        env = short_env()
        return train(short_agent(env, seed=seed), env, 15, seed=seed, val_seeds=[])
    a, b, c = run(3), run(3), run(4)
    assert np.array_equal(a.agent.q, b.agent.q) and np.array_equal(a.agent.visits, b.agent.visits)
    pd.testing.assert_frame_equal(a.history, b.history)
    assert not np.array_equal(a.agent.q, c.agent.q)
    assert a.history["workload_seed"].tolist() != c.history["workload_seed"].tolist()


def test_validation_does_not_change_training():
    env1, env2 = short_env(), short_env()
    a = train(short_agent(env1), env1, 10, seed=2, val_seeds=[])
    b = train(short_agent(env2), env2, 10, seed=2, eval_every=3, val_seeds=validation_seeds(1))
    assert np.array_equal(a.agent.q, b.agent.q)
    pd.testing.assert_frame_equal(a.history, b.history)


def test_learner_receives_terminated_not_truncated():
    """The env truncates at the time limit; the learner must see terminated=False there."""
    seen = []

    class Recorder(QLearningAgent):
        def observe(self, obs, action, reward, next_obs, terminated):
            seen.append(terminated)
            return super().observe(obs, action, reward, next_obs, terminated)

    env = short_env()
    train(Recorder.for_env(env), env, 2, seed=0, val_seeds=[])
    assert len(seen) == 96 and not any(seen)


def test_exclude_scenarios_never_trained_on():
    env = short_env(exclude_scenarios=("spike",))
    res = train(short_agent(env), env, 40, seed=0, val_seeds=[])
    assert "spike" not in set(res.history["scenario"])


def test_incompatible_agent_rejected():
    env = short_env()
    with pytest.raises(ValueError):
        train(QLearningAgent(obs_cfg=ObservationConfig(time_bins=2)), env, 1, seed=0, val_seeds=[])
    with pytest.raises(ValueError):
        train(short_agent(env), env, 0, seed=0)


def test_learning_clearly_beats_random_on_validation_traces():
    """AC8 (fast version): 400 episodes on the full-length default env."""
    env = CloudAutoscalingEnv()
    res = train(QLearningAgent.for_env(env, seed=0), env, 400, seed=0, eval_every=0, val_seeds=validation_seeds(1))
    v = res.validation[res.validation.scenario == "all"].set_index("episode")["return_env_mean"]
    rnd = evaluate(RandomPolicy(0), env, SCENARIOS, validation_seeds(1)).episodes["return_env"].mean()
    assert v.loc[400] > v.loc[0] + 30          # learned vs untrained (hold-only) agent
    assert v.loc[400] > rnd + 50               # learned vs random


# ----------------------------------------------------------------- config
def test_training_config_defaults_yaml_and_round_trip(tmp_path):
    t = TrainingConfig()
    assert (t.seeds, t.eval_every, t.val_seeds_per_scenario) == ((0, 1, 2), 100, 2)
    assert t.val_seeds == validation_seeds(2)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.training == t and cfg == ProjectConfig()
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert tuple(raw) == PROJECT_SECTIONS and PROJECT_SECTIONS[-3:] == ("q_learning", "training", "dqn")  # Module 7: + dqn
    c2 = config_from_dict({"q_learning": {"gamma": 0.9, "n_episodes": 50}, "training": {"seeds": [7, 8]}})
    p = tmp_path / "rt.yaml"
    p.write_text(yaml.safe_dump(c2.to_dict()))
    assert load_config(p) == c2 and c2.training.seeds == (7, 8) and c2.q_learning.gamma == 0.9


@pytest.mark.parametrize("text", [
    "training:\n  seeds: []\n", "training:\n  seeds: [1, 1]\n", "training:\n  seeds: [-1]\n",
    "training:\n  eval_every: -5\n", "training:\n  val_seeds_per_scenario: 0\n", "training:\n  sedes: [1]\n",
    "q_learning:\n  gamma: 1.0\n", "q_learning:\n  episodes: 10\n", "q_learning: [1]\n",
])
def test_bad_training_or_q_learning_yaml_raises(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_config(p)


def test_load_config_still_needs_no_gymnasium_or_torch():
    code = ("import sys; from autoscale_rl.config import load_config; "
            f"c = load_config(r'{ROOT / 'configs' / 'default.yaml'}'); assert c.q_learning.n_episodes > 0; "
            "assert 'gymnasium' not in sys.modules and 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_env_from_config_time_bins_override_gives_matching_agent():
    cfg = ProjectConfig()
    env = env_from_config(cfg, observation={**cfg.env.observation.to_dict(), "time_bins": 4})
    ag = QLearningAgent.for_env(env, cfg.q_learning)
    assert ag.n_states == 1440 and ag.cfg == cfg.q_learning
