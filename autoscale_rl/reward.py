"""Reward function for the autoscaling MDP.

Module 3 of autoscale_rl. Original implementation. The idea of building the reward from
separate cost / SLA / low-utilisation / action-change components is referenced from
rah-ds/Cloud-Autoscaling-using-RL (MIT) @ 7b2eed4, src/agent/cloud_autoscaling_env.py;
no code was copied. Unlike the reference, all weights are configurable, all terms are
penalties (no bonus band), and the inputs are normalised.

    r_t = - w_cost  * n_t / N_max
          - w_sla   * 1[cpu_util > sla_util]
          - w_over  * 1[over-provisioned]
          - w_chg   * 1[a_t != hold]
          - w_drop  * dropped_t / D_max

Every term is <= 0, so r_t <= 0 and the best possible step reward is 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from .config import ClusterConfig
from .simulator import ACTION_HOLD, StepOutcome, _as_real, _read_yaml, validate_action

WEIGHT_NAMES = ("w_cost", "w_sla", "w_over", "w_chg", "w_drop")
BREAKDOWN_KEYS = ("cost", "sla", "over", "change", "drop", "total")


@dataclass(frozen=True)
class RewardConfig:
    """Non-negative, finite reward weights. Defaults equal the 'balanced' preset."""

    w_cost: float = 1.0
    w_sla: float = 1.0
    w_over: float = 0.1
    w_chg: float = 0.05
    w_drop: float = 1.0

    def __post_init__(self) -> None:
        for name in WEIGHT_NAMES:
            v = _as_real(name, getattr(self, name))
            if v < 0:
                raise ValueError(f"{name} must be >= 0, got {v}")
            object.__setattr__(self, name, v)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "RewardConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown reward keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def _performance_preset(lam: float) -> RewardConfig:
    """Efficiency weights fixed; performance weights (w_sla, w_drop) scaled by ``lam``."""
    return RewardConfig(w_cost=1.0, w_sla=lam, w_over=0.1, w_chg=0.05, w_drop=lam)


# One-factor design for the reward study (Module 9): only lambda changes.
PRESET_LAMBDAS = {"cost_focused": 0.25, "balanced": 1.0, "sla_focused": 4.0}
REWARD_PRESETS: dict[str, RewardConfig] = {k: _performance_preset(v) for k, v in PRESET_LAMBDAS.items()}
DEFAULT_PRESET = "balanced"


def reward_preset(name: str) -> RewardConfig:
    try:
        return REWARD_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown reward preset {name!r}; choose from {sorted(REWARD_PRESETS)}") from None


def compute_reward(
    outcome: StepOutcome, action: int, cfg: RewardConfig | None = None
) -> tuple[float, dict[str, float]]:
    """Reward for one step and its per-term breakdown (each term <= 0; 'total' = sum)."""
    cfg = cfg or REWARD_PRESETS[DEFAULT_PRESET]
    a = validate_action(action)
    terms = {
        "cost": -cfg.w_cost * outcome.server_fraction,
        "sla": -cfg.w_sla * float(outcome.sla_violation),
        "over": -cfg.w_over * float(outcome.over_provisioned),
        "change": -cfg.w_chg * float(a != ACTION_HOLD),
        "drop": -cfg.w_drop * outcome.dropped_fraction,
    }
    terms = {k: v + 0.0 for k, v in terms.items()}  # normalise -0.0 to 0.0
    total = float(sum(terms.values()))
    terms["total"] = total
    return total, terms


def sla_exchange_rate(cfg: RewardConfig, cluster: ClusterConfig | None = None) -> float:
    """How many server-steps one SLA-violation step is worth: w_sla / (w_cost / N_max)."""
    cluster = cluster or ClusterConfig()
    if cfg.w_cost == 0:
        return math.inf
    return cfg.w_sla / (cfg.w_cost / cluster.max_servers)


# --------------------------------------------------------------------------- YAML loading
_REWARD_SECTION_KEYS = frozenset({"default_preset", "presets"})


def load_reward_presets(path: str | Path | None = None) -> tuple[dict[str, RewardConfig], str]:
    """Load ``reward.presets`` and ``reward.default_preset`` (strict keys)."""
    section = _read_yaml(path).get("reward") or {}
    if not isinstance(section, dict):
        raise ValueError("reward section must be a mapping")
    unknown = set(section) - _REWARD_SECTION_KEYS
    if unknown:
        raise ValueError(f"unknown reward section keys: {sorted(unknown)}")
    raw = section.get("presets") or {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError("reward.presets must be a non-empty mapping")
    presets = {str(name): RewardConfig.from_dict(w) for name, w in raw.items()}
    default = section.get("default_preset", DEFAULT_PRESET)
    if default not in presets:
        raise ValueError(f"default_preset {default!r} not in presets {sorted(presets)}")
    return presets, default


def load_reward_config(path: str | Path | None = None, preset: str | None = None) -> RewardConfig:
    presets, default = load_reward_presets(path)
    name = preset or default
    if name not in presets:
        raise ValueError(f"unknown reward preset {name!r}; choose from {sorted(presets)}")
    return presets[name]
