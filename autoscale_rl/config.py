"""Typed configuration for the autoscaling project.

All tunable numbers live here (defaults) or in a YAML file under ``configs/``.
Later modules (simulator, reward, env, agents) add their own sections; this
chat defines only what the workload generator needs.

Original code (not adapted from the reference repository).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

MINUTES_PER_DAY = 24 * 60


@dataclass(frozen=True)
class ClusterConfig:
    """Size and capacity of the simulated cluster.

    The workload generator uses these values only to keep every trace
    *feasible*: peak demand must be servable at ``max_servers`` without
    exceeding ``sla_util``.
    """

    min_servers: int = 1
    max_servers: int = 20
    server_capacity: float = 100.0  # requests/s one server can process at 100% CPU
    sla_util: float = 0.85  # CPU utilization above this counts as an SLA violation

    def __post_init__(self) -> None:
        if self.min_servers < 1:
            raise ValueError("min_servers must be >= 1")
        if self.max_servers < self.min_servers:
            raise ValueError("max_servers must be >= min_servers")
        if self.server_capacity <= 0:
            raise ValueError("server_capacity must be > 0")
        if not 0.0 < self.sla_util <= 1.0:
            raise ValueError("sla_util must be in (0, 1]")

    @property
    def max_feasible_demand(self) -> float:
        """Largest demand (req/s) servable at max_servers without an SLA violation."""
        return self.sla_util * self.max_servers * self.server_capacity


@dataclass(frozen=True)
class WorkloadConfig:
    """Time resolution and episode length of workload traces."""

    step_minutes: int = 5
    episode_length: int = 288  # 288 x 5 min = 1 simulated day
    headroom: float = 0.95  # traces are capped at headroom * max_feasible_demand

    def __post_init__(self) -> None:
        if self.step_minutes <= 0 or MINUTES_PER_DAY % self.step_minutes != 0:
            raise ValueError("step_minutes must be a positive divisor of 1440")
        if self.episode_length < 1:
            raise ValueError("episode_length must be >= 1")
        if not 0.0 < self.headroom <= 1.0:
            raise ValueError("headroom must be in (0, 1]")

    @property
    def steps_per_day(self) -> int:
        return MINUTES_PER_DAY // self.step_minutes


@dataclass(frozen=True)
class ProjectConfig:
    seed: int = 0
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, data: dict[str, Any] | None, section: str):
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load a YAML config; missing keys fall back to defaults, unknown keys raise."""
    if path is None:
        return ProjectConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    allowed = {"seed", "cluster", "workload"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown top-level config section(s): {sorted(unknown)}")
    return ProjectConfig(
        seed=int(raw.get("seed", 0)),
        cluster=_build(ClusterConfig, raw.get("cluster"), "cluster"),
        workload=_build(WorkloadConfig, raw.get("workload"), "workload"),
    )
