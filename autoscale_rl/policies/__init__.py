"""Policies evaluated by the harness: the common interface and the non-learning baselines.
Learned agents (Modules 6-7) implement the same interface."""

from .base import BasePolicy, Policy, servers_from_obs
from .baselines import (
    BaselineConfig,
    CPUThresholdPolicy,
    RandomPolicy,
    StaticPolicy,
    fit_static_by_scenario,
    fit_static_servers,
    make_baselines,
)

__all__ = [
    "BasePolicy", "Policy", "servers_from_obs", "BaselineConfig", "CPUThresholdPolicy", "RandomPolicy",
    "StaticPolicy", "fit_static_by_scenario", "fit_static_servers", "make_baselines",
]
