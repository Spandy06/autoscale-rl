"""Environment settings (``env:`` section of configs/default.yaml).

Module 5 refactor of autoscale_rl. ``EnvConfig`` was defined in ``env.py`` in Module 4; it moved
here *unchanged* so that ``config.ProjectConfig`` can hold it without importing gymnasium
(config + workloads must stay usable with numpy/matplotlib only). ``env.py`` re-exports
``EnvConfig``, ``INITIAL_SERVER_MODES`` and ``load_env_config``, so existing imports keep working.

Original implementation.
"""

from __future__ import annotations

import numbers
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .observation import ObservationConfig
from .reward import DEFAULT_PRESET, KNOWN_PRESETS
from .simulator import _read_yaml
from .workloads import SCENARIOS

INITIAL_SERVER_MODES = ("required", "min", "max")


@dataclass(frozen=True)
class EnvConfig:
    """Environment settings (YAML section ``env:``).

    reward_preset: name of a preset in reward.KNOWN_PRESETS (study + Module 12 extras; ignored if a RewardConfig
        is passed to the env directly).
    initial_servers: "required" (= required_servers(d_0)), "min", "max", or an int.
    exclude_scenarios: scenarios never sampled for *training* resets (unseen-workload test).
    observation: ObservationConfig settings.
    """

    reward_preset: str = DEFAULT_PRESET
    initial_servers: str | int = "required"
    exclude_scenarios: tuple[str, ...] = ()
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    def __post_init__(self) -> None:
        if self.reward_preset not in KNOWN_PRESETS:
            raise ValueError(f"unknown reward_preset {self.reward_preset!r}; choose from {sorted(KNOWN_PRESETS)}")
        init = self.initial_servers
        if isinstance(init, bool) or not (
            init in INITIAL_SERVER_MODES or isinstance(init, (numbers.Integral, np.integer))
        ):
            raise ValueError(f"initial_servers must be one of {INITIAL_SERVER_MODES} or an int, got {init!r}")
        excl = tuple(self.exclude_scenarios)
        bad = set(excl) - set(SCENARIOS)
        if bad:
            raise ValueError(f"unknown scenarios in exclude_scenarios: {sorted(bad)}")
        if len(set(excl)) >= len(SCENARIOS):
            raise ValueError("exclude_scenarios must leave at least one training scenario")
        object.__setattr__(self, "exclude_scenarios", excl)
        if isinstance(self.observation, Mapping):
            object.__setattr__(self, "observation", ObservationConfig.from_dict(self.observation))
        elif not isinstance(self.observation, ObservationConfig):
            raise ValueError("observation must be an ObservationConfig or a mapping")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "EnvConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown env keys: {sorted(unknown)}")
        if "exclude_scenarios" in data:
            data["exclude_scenarios"] = tuple(data["exclude_scenarios"] or ())
        if "observation" in data:
            data["observation"] = ObservationConfig.from_dict(data["observation"])
        return cls(**data)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["exclude_scenarios"] = list(self.exclude_scenarios)
        d["observation"] = self.observation.to_dict()
        return d


def load_env_config(path: str | Path | None = None) -> EnvConfig:
    """Load the ``env:`` section of a project YAML (default: configs/default.yaml), strict keys."""
    return EnvConfig.from_dict(_read_yaml(path).get("env"))
