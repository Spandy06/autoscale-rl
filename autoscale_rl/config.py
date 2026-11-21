"""Typed configuration for the autoscaling project.

All tunable numbers live here (defaults) or in ``configs/default.yaml``.

Module 2 defined ``seed``, ``cluster`` and ``workload``. Module 5 merged the sections that
Modules 3-4 had kept in ``configs/simulator_reward.yaml`` (``simulator``, ``reward``, ``env``) and
added ``baselines`` and ``evaluation``, so ``configs/default.yaml`` is now the single project
config and ``load_config`` validates all of it. Module 6 added ``q_learning`` and ``training``;
Module 7 added ``dqn`` (class in the torch-free ``agents/dqn_config.py``).

The section classes for the later modules are defined in their own modules (which import this
one), so they are imported lazily inside functions here to avoid an import cycle. None of them
imports gymnasium or torch: ``load_config`` still works with numpy/pandas/pyyaml only.

Original code (not adapted from the reference repository).
"""

from __future__ import annotations

import numbers
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import yaml

if TYPE_CHECKING:  # only for type hints; real imports are lazy (see module docstring)
    from .env_config import EnvConfig
    from .evaluation import EvaluationConfig
    from .policies.baselines import BaselineConfig
    from .reward import RewardSettings
    from .simulator import SimulatorConfig
    from .agents.q_learning import QLearningConfig
    from .training import TrainingConfig
    from .agents.dqn_config import DQNConfig

MINUTES_PER_DAY = 24 * 60
DEFAULT_CONFIG_YAML = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
PROJECT_SECTIONS = ("seed", "cluster", "workload", "simulator", "reward", "env", "baselines", "evaluation",
                    "q_learning", "training", "dqn")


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


# ------------------------------------------------------------------ lazy section classes
def _simulator_cls():
    from .simulator import SimulatorConfig
    return SimulatorConfig


def _reward_cls():
    from .reward import RewardSettings
    return RewardSettings


def _env_cls():
    from .env_config import EnvConfig
    return EnvConfig


def _baselines_cls():
    from .policies.baselines import BaselineConfig
    return BaselineConfig


def _evaluation_cls():
    from .evaluation import EvaluationConfig
    return EvaluationConfig


def _q_learning_cls():
    from .agents.q_learning import QLearningConfig
    return QLearningConfig


def _training_cls():
    from .training import TrainingConfig
    return TrainingConfig


def _dqn_cls():
    from .agents.dqn_config import DQNConfig
    return DQNConfig


# section name -> factory of its class (each class has from_dict / to_dict)
_SECTION_CLASSES = {
    "simulator": _simulator_cls,
    "reward": _reward_cls,
    "env": _env_cls,
    "baselines": _baselines_cls,
    "evaluation": _evaluation_cls,
    "q_learning": _q_learning_cls,
    "training": _training_cls,
    "dqn": _dqn_cls,
}


@dataclass(frozen=True)
class ProjectConfig:
    """Every setting of the project, validated as a whole.

    Cross-section rules (checked in ``__post_init__``):
    * ``simulator.over_util < cluster.sla_util``
    * ``env.reward_preset`` is one of ``reward.presets``
    * an integer ``env.initial_servers`` / ``baselines.static_servers`` lies in the cluster bounds
    """

    seed: int = 0
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    simulator: "SimulatorConfig" = field(default_factory=lambda: _simulator_cls()())
    reward: "RewardSettings" = field(default_factory=lambda: _reward_cls()())
    env: "EnvConfig" = field(default_factory=lambda: _env_cls()())
    baselines: "BaselineConfig" = field(default_factory=lambda: _baselines_cls()())
    evaluation: "EvaluationConfig" = field(default_factory=lambda: _evaluation_cls()())
    q_learning: "QLearningConfig" = field(default_factory=lambda: _q_learning_cls()())
    training: "TrainingConfig" = field(default_factory=lambda: _training_cls()())
    dqn: "DQNConfig" = field(default_factory=lambda: _dqn_cls()())

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, numbers.Integral) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {self.seed!r}")
        for name, cls_factory in _SECTION_CLASSES.items():
            if not isinstance(getattr(self, name), cls_factory()):
                raise ValueError(f"section {name!r} has the wrong type: {type(getattr(self, name)).__name__}")
        if self.simulator.over_util >= self.cluster.sla_util:
            raise ValueError(
                f"simulator.over_util ({self.simulator.over_util}) must be below cluster.sla_util "
                f"({self.cluster.sla_util})"
            )
        if self.env.reward_preset not in self.reward.presets:
            raise ValueError(
                f"env.reward_preset {self.env.reward_preset!r} not in reward.presets {sorted(self.reward.presets)}"
            )
        lo, hi = self.cluster.min_servers, self.cluster.max_servers
        for label, value in (("env.initial_servers", self.env.initial_servers),
                             ("baselines.static_servers", self.baselines.static_servers)):
            if not isinstance(value, str) and not lo <= int(value) <= hi:
                raise ValueError(f"{label}={value} outside cluster bounds [{lo}, {hi}]")

    def to_dict(self) -> dict[str, Any]:
        """YAML-shaped dict; ``load_config`` of a file containing it gives back an equal config."""
        out: dict[str, Any] = {"seed": self.seed, "cluster": asdict(self.cluster), "workload": asdict(self.workload)}
        for name in _SECTION_CLASSES:
            out[name] = getattr(self, name).to_dict()
        return out


def _build(cls: type, data: dict[str, Any] | None, section: str):
    data = data or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"section '{section}' must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**data)


def config_from_dict(raw: Mapping[str, Any] | None) -> ProjectConfig:
    """Build a ``ProjectConfig`` from a YAML-shaped dict; missing keys use defaults, unknown keys raise."""
    raw = dict(raw or {})
    unknown = set(raw) - set(PROJECT_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown top-level config section(s): {sorted(unknown)}")
    for name in PROJECT_SECTIONS[1:]:
        if raw.get(name) is not None and not isinstance(raw[name], Mapping):
            raise ValueError(f"section '{name}' must be a mapping, got {type(raw[name]).__name__}")
    sections = {name: _SECTION_CLASSES[name]().from_dict(raw.get(name)) for name in _SECTION_CLASSES}
    return ProjectConfig(
        seed=raw.get("seed", 0),
        cluster=_build(ClusterConfig, raw.get("cluster"), "cluster"),
        workload=_build(WorkloadConfig, raw.get("workload"), "workload"),
        **sections,
    )


def _deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """``over`` on top of ``base``: nested mappings are merged key by key, anything else replaces."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, Mapping) and isinstance(out.get(k), Mapping) else v
    return out


def read_config_dict(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The YAML-shaped dict of a config file, with ``extends: <file>`` resolved (Module 12).

    ``extends`` names another config file (relative to this one); this file's keys are deep-merged on top
    of it, so an overlay only lists what it adds or changes (e.g. configs/extras.yaml adds two reward
    presets to configs/default.yaml). Chains are allowed, cycles raise."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"config 'extends' cycle: {' -> '.join(str(p) for p in _seen + (path,))}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: top level must be a mapping")
    raw = dict(raw)
    base = raw.pop("extends", None)
    if base is None:
        return raw
    if not isinstance(base, str) or not base:
        raise ValueError(f"{path}: 'extends' must be a file name")
    return _deep_merge(read_config_dict(path.parent / base, _seen + (path,)), raw)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load a YAML config; missing keys fall back to defaults, unknown keys raise.

    ``path=None`` returns the code defaults (equal to configs/default.yaml, which is tested).
    A top-level ``extends: <file>`` loads that file first and merges this one on top (Module 12).
    """
    if path is None:
        return ProjectConfig()
    return config_from_dict(read_config_dict(path))
