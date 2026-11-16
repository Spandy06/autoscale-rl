from pathlib import Path

import pytest

from autoscale_rl.config import ClusterConfig, ProjectConfig, WorkloadConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_matches_dataclass_defaults():
    assert load_config(ROOT / "configs" / "default.yaml") == ProjectConfig()
    assert load_config(None) == ProjectConfig()


def test_derived_values():
    assert ClusterConfig().max_feasible_demand == pytest.approx(0.85 * 20 * 100.0)
    assert WorkloadConfig().steps_per_day == 288
    assert WorkloadConfig(step_minutes=1).steps_per_day == 1440


def test_partial_yaml_uses_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("cluster:\n  max_servers: 10\n")
    cfg = load_config(p)
    assert cfg.cluster.max_servers == 10
    assert cfg.cluster.server_capacity == 100.0
    assert cfg.workload == WorkloadConfig()


@pytest.mark.parametrize(
    "text",
    [
        "cluster:\n  max_server: 10\n",  # typo in key
        "clustr:\n  max_servers: 10\n",  # typo in section
        "cluster:\n  max_servers: 0\n",  # below min_servers
        "cluster:\n  sla_util: 1.5\n",
        "workload:\n  step_minutes: 7\n",  # does not divide a day
        "workload:\n  headroom: 0\n",
    ],
)
def test_bad_config_raises(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_config(p)


# ---------------------------------------------------------------- Module 5: merged config
import subprocess
import sys

import yaml

from autoscale_rl.config import PROJECT_SECTIONS, config_from_dict
from autoscale_rl.env_config import EnvConfig
from autoscale_rl.evaluation import EvaluationConfig
from autoscale_rl.policies.baselines import BaselineConfig
from autoscale_rl.reward import REWARD_PRESETS, RewardConfig, RewardSettings, load_reward_presets
from autoscale_rl.simulator import SimulatorConfig, load_simulator_config
from autoscale_rl.env_config import load_env_config

DEFAULT_YAML = ROOT / "configs" / "default.yaml"


def test_default_yaml_has_every_section_with_typed_values():
    raw = yaml.safe_load(DEFAULT_YAML.read_text())
    assert tuple(raw) == PROJECT_SECTIONS
    cfg = load_config(DEFAULT_YAML)
    assert isinstance(cfg.simulator, SimulatorConfig) and cfg.simulator == SimulatorConfig()
    assert isinstance(cfg.reward, RewardSettings) and cfg.reward.presets == REWARD_PRESETS
    assert cfg.reward.default_preset == "balanced" and cfg.reward.get() == REWARD_PRESETS["balanced"]
    assert cfg.env == EnvConfig() and cfg.baselines == BaselineConfig() and cfg.evaluation == EvaluationConfig()


def test_old_section_loaders_read_the_merged_file():
    """simulator_reward.yaml is retired; Module 3/4 loaders now read configs/default.yaml."""
    assert not (ROOT / "configs" / "simulator_reward.yaml").exists()
    cfg = load_config(DEFAULT_YAML)
    assert load_simulator_config() == cfg.simulator
    assert load_reward_presets() == (cfg.reward.presets, cfg.reward.default_preset)
    assert load_env_config() == cfg.env


def test_to_dict_round_trips_through_yaml(tmp_path):
    cfg = config_from_dict({"seed": 3, "cluster": {"max_servers": 12}, "env": {"reward_preset": "sla_focused",
                            "exclude_scenarios": ["spike"]}, "baselines": {"threshold_up": 0.8},
                            "evaluation": {"n_seeds": 4, "scenarios": ["low", "peak"]}})
    p = tmp_path / "rt.yaml"
    p.write_text(yaml.safe_dump(cfg.to_dict()))
    assert load_config(p) == cfg
    assert load_config(None).to_dict() == ProjectConfig().to_dict()


def test_partial_yaml_new_sections_use_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("env:\n  reward_preset: cost_focused\nevaluation:\n  n_seeds: 3\n")
    cfg = load_config(p)
    assert cfg.env.reward_preset == "cost_focused" and cfg.evaluation.n_seeds == 3
    assert cfg.simulator == SimulatorConfig() and cfg.baselines == BaselineConfig()
    assert cfg.evaluation.seeds == [2**30, 2**30 + 1, 2**30 + 2]


@pytest.mark.parametrize(
    "text",
    [
        "simulator:\n  over_utl: 0.3\n",                                   # unknown key, each new section
        "reward:\n  presets: {balanced: {w_cost: 1, w_slaa: 1}}\n",
        "env:\n  bogus: 1\n",
        "baselines:\n  threshold_upp: 0.8\n",
        "evaluation:\n  seeds: 3\n",
        "simulator:\n  over_util: 0.9\n",                                  # over_util >= sla_util
        "cluster:\n  sla_util: 0.25\n",                                    # same rule, other side
        "reward:\n  default_preset: a\n  presets: {a: {w_cost: 1}}\n",     # env preset 'balanced' missing
        "env:\n  initial_servers: 25\n",                                   # outside cluster bounds
        "cluster:\n  max_servers: 5\nbaselines:\n  static_servers: 8\n",
        "baselines:\n  threshold_up: 0.3\n  threshold_down: 0.35\n",       # down >= up
        "evaluation:\n  scenarios: [steady, flood]\n",
        "evaluation:\n  n_seeds: 0\n",
        "seed: -1\n",
        "simulator: [1, 2]\n",                                             # section not a mapping
    ],
)
def test_bad_merged_config_raises(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_config(p)


def test_load_config_does_not_need_gymnasium():
    """Config + workloads stay usable without the RL extras (Module 2 promise)."""
    code = ("import sys; from autoscale_rl.config import load_config; "
            f"load_config(r'{DEFAULT_YAML}'); import autoscale_rl.workloads; "
            "assert 'gymnasium' not in sys.modules and 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_make_env_uses_cluster_workload_and_reward_weights_from_yaml(tmp_path):
    from autoscale_rl.env import make_env
    p = tmp_path / "c.yaml"
    p.write_text("cluster: {max_servers: 10}\nworkload: {episode_length: 48}\n"
                 "reward:\n  presets:\n    balanced: {w_cost: 2.0, w_sla: 3.0, w_over: 0.0, w_chg: 0.0, w_drop: 1.0}\n")
    env = make_env(config_path=p)
    assert env.cluster.max_servers == 10 and env.workload.episode_length == 48
    assert env.reward_cfg == RewardConfig(w_cost=2.0, w_sla=3.0, w_over=0.0, w_chg=0.0, w_drop=1.0)
    env.reset(seed=0)
    assert env.horizon == 48
