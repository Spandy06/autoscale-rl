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
