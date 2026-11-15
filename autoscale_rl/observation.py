"""Observation builder and Q-Learning discretiser (Module 4 of autoscale_rl).

Original implementation. The reference repository (rah-ds/Cloud-Autoscaling-using-RL @ 7b2eed4)
gives both its Q-table and its DQN the same three coarse buckets; here the DQN gets a continuous
vector and Q-Learning gets a discretisation *of that same vector* (recommendation R3), so the two
agents see the same information at different resolutions.

Continuous observation at decision step t (float32, shape (6,)):

    index  name          definition                                  range
    0      cpu_util      d_t / (n_t * C), clipped to [0, util_clip]  [0, util_clip]
    1      server_frac   n_t / N_max                                 [N_min/N_max, 1]
    2      demand_frac   d_t / D_max, clipped to [0, demand_clip]    [0, demand_clip]
    3      demand_delta  (d_t - d_{t-1}) / D_max, clipped to [-1, 1] (0 at t = 0)
    4      tod_sin       sin(2*pi*hour_t / 24)                        [-1, 1]
    5      tod_cos       cos(2*pi*hour_t / 24)                        [-1, 1]

hour_t = (t * step_minutes / 60) mod 24; traces start at 00:00. n_t is the server count that
served d_t, so cpu_util is the utilisation the agent has just experienced.

Discrete state for Q-Learning: (util_bin, servers, trend_bin[, time_bin]) flattened to one int.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Sequence

import numpy as np

from .config import ClusterConfig, WorkloadConfig
from .simulator import _as_real

OBS_NAMES = ("cpu_util", "server_frac", "demand_frac", "demand_delta", "tod_sin", "tod_cos")
OBS_DIM = len(OBS_NAMES)
TREND_NAMES = ("falling", "flat", "rising")


@dataclass(frozen=True)
class ObservationConfig:
    """Observation and discretisation settings.

    util_clip: upper clip of observed utilisation (overload above this is indistinguishable).
    demand_clip: upper clip of demand / D_max (traces never exceed headroom = 0.95).
    util_edges: increasing interior bin edges for utilisation; len(util_edges) + 1 bins.
        Bins are right-closed, (a, b], so utilisation exactly 0.85 falls in the
        non-violating bin, matching the simulator's SLA rule.
    trend_threshold: |demand_delta| above this (fraction of D_max per step) counts as
        rising / falling; otherwise flat.
    time_bins: number of equal time-of-day bins in the discrete state (1 = time not used).
    """

    util_clip: float = 2.0
    demand_clip: float = 1.5
    util_edges: tuple[float, ...] = (0.30, 0.50, 0.70, 0.85, 1.00)
    trend_threshold: float = 0.03
    time_bins: int = 1

    def __post_init__(self) -> None:
        uc = _as_real("util_clip", self.util_clip)
        dc = _as_real("demand_clip", self.demand_clip)
        tt = _as_real("trend_threshold", self.trend_threshold)
        edges = tuple(_as_real("util_edges", e) for e in self.util_edges)
        if uc <= 1.0:
            raise ValueError(f"util_clip must be > 1 so overload is visible, got {uc}")
        if dc < 1.0:
            raise ValueError(f"demand_clip must be >= 1, got {dc}")
        if not 0.0 < tt < 1.0:
            raise ValueError(f"trend_threshold must be in (0, 1), got {tt}")
        if not edges or any(b <= a for a, b in zip(edges, edges[1:])) or edges[0] <= 0 or edges[-1] >= uc:
            raise ValueError(f"util_edges must be strictly increasing inside (0, util_clip), got {edges}")
        tb = self.time_bins
        if isinstance(tb, bool) or not isinstance(tb, (int, np.integer)) or not 1 <= int(tb) <= 288:
            raise ValueError(f"time_bins must be an int in [1, 288], got {tb!r}")
        object.__setattr__(self, "util_clip", uc)
        object.__setattr__(self, "demand_clip", dc)
        object.__setattr__(self, "trend_threshold", tt)
        object.__setattr__(self, "util_edges", edges)
        object.__setattr__(self, "time_bins", int(tb))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ObservationConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown observation keys: {sorted(unknown)}")
        if "util_edges" in data:
            data["util_edges"] = tuple(data["util_edges"])
        return cls(**data)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["util_edges"] = list(d["util_edges"])
        return d


def observation_bounds(cluster: ClusterConfig, obs_cfg: ObservationConfig) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) of the continuous observation, for gymnasium.spaces.Box."""
    low = np.array([0.0, cluster.min_servers / cluster.max_servers, 0.0, -1.0, -1.0, -1.0], dtype=np.float32)
    high = np.array([obs_cfg.util_clip, 1.0, obs_cfg.demand_clip, 1.0, 1.0, 1.0], dtype=np.float32)
    return low, high


def hour_of_day(t: int, workload: WorkloadConfig) -> float:
    return (t * workload.step_minutes / 60.0) % 24.0


def build_observation(
    servers: int,
    demand: float,
    prev_demand: float | None,
    t: int,
    cluster: ClusterConfig,
    workload: WorkloadConfig,
    obs_cfg: ObservationConfig,
) -> np.ndarray:
    """Continuous observation vector (float32, shape (OBS_DIM,)). See module docstring."""
    d_max = cluster.max_feasible_demand
    util = demand / (servers * cluster.server_capacity)
    delta = 0.0 if prev_demand is None else (demand - prev_demand) / d_max
    angle = 2.0 * math.pi * hour_of_day(t, workload) / 24.0
    obs = np.array(
        [
            min(util, obs_cfg.util_clip),
            servers / cluster.max_servers,
            min(demand / d_max, obs_cfg.demand_clip),
            max(-1.0, min(1.0, delta)),
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=np.float32,
    )
    low, high = observation_bounds(cluster, obs_cfg)
    return np.clip(obs, low, high)  # guards against float32 rounding just outside the box


class Discretizer:
    """Maps the continuous observation to a discrete state for tabular Q-Learning.

    State tuple (util_bin, servers_index, trend_bin, time_bin) with sizes
    (len(util_edges)+1, N_max-N_min+1, 3, time_bins), flattened row-major to one int in
    [0, n_states). Uses only the observation vector, so Q-Learning sees no information
    the DQN does not.
    """

    def __init__(self, cluster: ClusterConfig | None = None, obs_cfg: ObservationConfig | None = None):
        self.cluster = cluster or ClusterConfig()
        self.cfg = obs_cfg or ObservationConfig()
        self._edges = np.asarray(self.cfg.util_edges, dtype=np.float64)
        self.shape = (
            len(self._edges) + 1,
            self.cluster.max_servers - self.cluster.min_servers + 1,
            len(TREND_NAMES),
            self.cfg.time_bins,
        )
        self.n_states = int(np.prod(self.shape))

    # Small tolerance so float32 storage of e.g. 0.85 does not flip bins.
    _EPS = 1e-6

    def util_bin(self, util: float) -> int:
        # right-closed bins: edges[i-1] < u <= edges[i] -> i
        return int(np.searchsorted(self._edges, float(util) - self._EPS, side="left"))

    def trend_bin(self, delta: float) -> int:
        if delta > self.cfg.trend_threshold:
            return 2
        if delta < -self.cfg.trend_threshold:
            return 0
        return 1

    def time_bin(self, tod_sin: float, tod_cos: float) -> int:
        if self.cfg.time_bins == 1:
            return 0
        frac = (math.atan2(tod_sin, tod_cos) / (2.0 * math.pi)) % 1.0  # 0 at 00:00
        return min(int(frac * self.cfg.time_bins + 1e-9), self.cfg.time_bins - 1)

    def servers_index(self, server_frac: float) -> int:
        n = int(round(float(server_frac) * self.cluster.max_servers))
        n = min(self.cluster.max_servers, max(self.cluster.min_servers, n))
        return n - self.cluster.min_servers

    def to_tuple(self, obs: Sequence[float]) -> tuple[int, int, int, int]:
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"observation must have shape ({OBS_DIM},), got {obs.shape}")
        return (
            self.util_bin(obs[0]),
            self.servers_index(obs[1]),
            self.trend_bin(obs[3]),
            self.time_bin(obs[4], obs[5]),
        )

    def __call__(self, obs: Sequence[float]) -> int:
        return int(np.ravel_multi_index(self.to_tuple(obs), self.shape))

    def from_index(self, index: int) -> tuple[int, int, int, int]:
        return tuple(int(i) for i in np.unravel_index(int(index), self.shape))
