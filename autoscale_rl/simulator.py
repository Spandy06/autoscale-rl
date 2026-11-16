"""Cluster simulator: the endogenous (action-dependent) part of the autoscaling MDP.

Module 3 of autoscale_rl. Original implementation (no code from the reference repo).

Conventions
-----------
* Actions: 0 = scale down (-1 server), 1 = hold, 2 = scale up (+1 server).
  The new server count is clipped to [min_servers, max_servers].
* Timing: the agent observes demand d_t, chooses a_t, the server count becomes
  n_{t+1} = apply_action(n_t, a_t), and n_{t+1} serves d_{t+1}. The agent never sees
  the demand it is about to serve, so proactive scaling matters. ``transition`` implements
  exactly this step.
* All quantities are per 5-minute step (``WorkloadConfig.step_minutes``); demand is req/s.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .config import DEFAULT_CONFIG_YAML, PROJECT_SECTIONS, ClusterConfig

ACTION_DOWN = 0
ACTION_HOLD = 1
ACTION_UP = 2
ACTIONS = (ACTION_DOWN, ACTION_HOLD, ACTION_UP)
N_ACTIONS = len(ACTIONS)
ACTION_NAMES = {ACTION_DOWN: "scale_down", ACTION_HOLD: "hold", ACTION_UP: "scale_up"}
ACTION_DELTA = {ACTION_DOWN: -1, ACTION_HOLD: 0, ACTION_UP: +1}

# Tolerance for threshold comparisons so that values that are mathematically equal to a
# threshold (e.g. util 850/1000 vs sla_util 0.85) are never flagged due to float rounding.
TOL = 1e-9

# Module 5: simulator / reward / env settings were merged into configs/default.yaml;
# configs/simulator_reward.yaml is retired. The old name is kept as an alias.
DEFAULT_SIM_REWARD_YAML = DEFAULT_CONFIG_YAML
_TOP_LEVEL_KEYS = frozenset(PROJECT_SECTIONS)


# --------------------------------------------------------------------------- validation
def _as_real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_int(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (numbers.Integral, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def validate_action(action: Any) -> int:
    """Return ``action`` as an int in {0, 1, 2}; raise ValueError otherwise."""
    a = _check_int("action", action)
    if a not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}, got {a}")
    return a


def _check_servers(n: Any, cluster: ClusterConfig) -> int:
    n = _check_int("servers", n)
    if not cluster.min_servers <= n <= cluster.max_servers:
        raise ValueError(
            f"servers={n} outside [{cluster.min_servers}, {cluster.max_servers}]"
        )
    return n


def _check_demand(demand: Any) -> float:
    d = _as_real("demand", demand)
    if d < 0:
        raise ValueError(f"demand must be non-negative, got {d}")
    return d


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SimulatorConfig:
    """Simulator parameters that are not cluster bounds.

    over_util: CPU utilisation below which a step counts as over-provisioned
        (only when more than ``min_servers`` are running).
    price_per_server_step: notional cost of one server for one step.
    """

    over_util: float = 0.30
    price_per_server_step: float = 1.0

    def __post_init__(self) -> None:
        ou = _as_real("over_util", self.over_util)
        price = _as_real("price_per_server_step", self.price_per_server_step)
        if not 0.0 <= ou < 1.0:
            raise ValueError(f"over_util must be in [0, 1), got {ou}")
        if price < 0:
            raise ValueError(f"price_per_server_step must be >= 0, got {price}")
        object.__setattr__(self, "over_util", ou)
        object.__setattr__(self, "price_per_server_step", price)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SimulatorConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown simulator keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def _read_yaml(path: str | Path | None) -> dict:
    path = Path(path) if path is not None else DEFAULT_SIM_REWARD_YAML
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    unknown = set(data) - _TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown top-level sections {sorted(unknown)}")
    return data


def load_simulator_config(path: str | Path | None = None) -> SimulatorConfig:
    """Load the ``simulator:`` section of a project YAML (default: configs/default.yaml), strict."""
    return SimulatorConfig.from_dict(_read_yaml(path).get("simulator"))


# --------------------------------------------------------------------------- dynamics
@dataclass(frozen=True)
class StepOutcome:
    """What happens when ``servers`` servers face ``demand`` req/s for one step."""

    servers: int
    demand: float
    capacity: float           # servers * server_capacity (req/s at 100% CPU)
    cpu_util: float           # demand / capacity; > 1 means overload
    served: float             # min(demand, capacity)
    dropped: float            # max(0, demand - capacity)
    sla_violation: bool       # cpu_util > sla_util
    over_provisioned: bool    # cpu_util < over_util and servers > min_servers
    under_provisioned: bool   # dropped > 0
    cost: float               # servers * price_per_server_step
    required_servers: int     # fewest servers that keep cpu_util <= sla_util (clipped)
    server_fraction: float    # servers / max_servers (used by the reward)
    dropped_fraction: float   # dropped / max_feasible_demand (used by the reward)

    def as_dict(self) -> dict:
        return asdict(self)


def apply_action(servers: int, action: int, cluster: ClusterConfig | None = None) -> int:
    """New server count after ``action``, clipped to the cluster bounds."""
    cluster = cluster or ClusterConfig()
    n = _check_servers(servers, cluster)
    a = validate_action(action)
    return int(min(cluster.max_servers, max(cluster.min_servers, n + ACTION_DELTA[a])))


def required_servers(demand: float, cluster: ClusterConfig | None = None) -> int:
    """Fewest servers keeping utilisation <= sla_util, clipped to [min, max].

    ceil(d / (sla_util * C)); this is the clairvoyant 'oracle' allocation.
    """
    cluster = cluster or ClusterConfig()
    d = _check_demand(demand)
    raw = math.ceil(d / (cluster.sla_util * cluster.server_capacity) - TOL)
    return int(min(cluster.max_servers, max(cluster.min_servers, raw)))


def simulate_step(
    servers: int,
    demand: float,
    cluster: ClusterConfig | None = None,
    sim_cfg: SimulatorConfig | None = None,
) -> StepOutcome:
    """Serve ``demand`` with ``servers`` servers for one step."""
    cluster = cluster or ClusterConfig()
    sim_cfg = sim_cfg or SimulatorConfig()
    if sim_cfg.over_util >= cluster.sla_util:
        raise ValueError(
            f"over_util ({sim_cfg.over_util}) must be below sla_util ({cluster.sla_util})"
        )
    n = _check_servers(servers, cluster)
    d = _check_demand(demand)

    capacity = n * float(cluster.server_capacity)
    util = d / capacity
    dropped = max(0.0, d - capacity)
    return StepOutcome(
        servers=n,
        demand=d,
        capacity=capacity,
        cpu_util=util,
        served=min(d, capacity),
        dropped=dropped,
        sla_violation=bool(util > cluster.sla_util + TOL),
        over_provisioned=bool(n > cluster.min_servers and util < sim_cfg.over_util - TOL),
        under_provisioned=bool(dropped > 0.0),
        cost=n * sim_cfg.price_per_server_step,
        required_servers=required_servers(d, cluster),
        server_fraction=n / cluster.max_servers,
        dropped_fraction=dropped / cluster.max_feasible_demand,
    )


def transition(
    servers: int,
    action: int,
    next_demand: float,
    cluster: ClusterConfig | None = None,
    sim_cfg: SimulatorConfig | None = None,
) -> tuple[int, StepOutcome]:
    """One environment step: apply ``action`` to ``servers``, then serve ``next_demand``.

    Returns (new_servers, outcome). The env (Module 4) calls this with d_{t+1}.
    """
    new_n = apply_action(servers, action, cluster)
    return new_n, simulate_step(new_n, next_demand, cluster, sim_cfg)
