"""Non-learning baseline policies (Module 5 of autoscale_rl).

* ``CPUThresholdPolicy`` (requirement E5): scale up when observed CPU utilisation > ``up``,
  scale down when < ``down``, otherwise hold. Defaults 0.75 / 0.35 (fixed in planning).
* ``StaticPolicy`` (recommendation R6): a fixed server count all day, e.g. ``N_max`` or a size
  fitted on *training* traces with ``fit_static_servers``.
* ``RandomPolicy``: uniform random actions; a lower reference point only.

Attribution: the reference repository (rah-ds/Cloud-Autoscaling-using-RL @ 7b2eed4, MIT,
``ThresholdPolicy``) acts on a coarse utilisation *bucket*. It was referenced for the idea only;
no code was copied. This threshold rule acts on the real CPU value and never requests a change
it cannot make (at ``min_servers`` it does not scale down, at ``max_servers`` it does not scale
up), as a real autoscaler with min/max replica bounds would.
"""

from __future__ import annotations

import math
import numbers
import zlib
from dataclasses import asdict, dataclass, fields
from typing import Any, Iterable, Mapping

import numpy as np

from ..config import ClusterConfig, WorkloadConfig
from ..simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, N_ACTIONS, _as_real, required_servers
from ..workloads import EVAL_SEED_BASE, SCENARIOS, generate_workload
from .base import BasePolicy, servers_from_obs

STATIC_SIZE_MODES = ("max", "min")


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class BaselineConfig:
    """``baselines:`` section of configs/default.yaml.

    threshold_up / threshold_down: CPU-threshold rule (0 < down < up).
    static_servers: size of the fixed static baseline: "max", "min" or an int.
    static_quantile: quantile of the required server count used to size the fitted static
        baseline (``static_p95`` by default).
    static_fit_seeds: number of *training* workload seeds (0..k-1, all < 2**30) used for fitting.
    random_seed: base seed of the random policy.
    """

    threshold_up: float = 0.75
    threshold_down: float = 0.35
    static_servers: str | int = "max"
    static_quantile: float = 0.95
    static_fit_seeds: int = 20
    random_seed: int = 0

    def __post_init__(self) -> None:
        up = _as_real("threshold_up", self.threshold_up)
        down = _as_real("threshold_down", self.threshold_down)
        if not 0.0 < down < up:
            raise ValueError(f"need 0 < threshold_down < threshold_up, got {down}, {up}")
        q = _as_real("static_quantile", self.static_quantile)
        if not 0.0 < q <= 1.0:
            raise ValueError(f"static_quantile must be in (0, 1], got {q}")
        ss = self.static_servers
        if isinstance(ss, bool) or not (ss in STATIC_SIZE_MODES or isinstance(ss, (numbers.Integral, np.integer))):
            raise ValueError(f"static_servers must be one of {STATIC_SIZE_MODES} or an int, got {ss!r}")
        for name in ("static_fit_seeds", "random_seed"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (numbers.Integral, np.integer)) or v < 0:
                raise ValueError(f"{name} must be a non-negative int, got {v!r}")
        if self.static_fit_seeds < 1:
            raise ValueError("static_fit_seeds must be >= 1")
        object.__setattr__(self, "threshold_up", up)
        object.__setattr__(self, "threshold_down", down)
        object.__setattr__(self, "static_quantile", q)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "BaselineConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown baselines keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- policies
class CPUThresholdPolicy(BasePolicy):
    """Reactive CPU-threshold autoscaler.

    Decision at step t uses only the observed utilisation u_t = d_t / (n_t C) (obs[0]) and the
    current count n_t (obs[1]):  u_t > up -> scale up;  u_t < down -> scale down;  else hold.
    A change that the bounds would clip is replaced by hold. A utilisation exactly equal to a
    threshold holds (tolerance 1e-6 against float32 rounding of the observation).

    With the defaults, 2 * down = 0.70 < up = 0.75: removing one server from any n >= 2 with
    u < 0.35 gives u' = u n / (n - 1) < 0.70, so a scale-down never by itself triggers a
    scale-up on the next step (no oscillation when demand is unchanged).
    """

    def __init__(self, up: float = 0.75, down: float = 0.35, cluster: ClusterConfig | None = None,
                 name: str = "threshold"):
        up, down = _as_real("up", up), _as_real("down", down)
        if not 0.0 < down < up:
            raise ValueError(f"need 0 < down < up, got down={down}, up={up}")
        self.up, self.down = up, down
        self.cluster = cluster or ClusterConfig()
        self.name = name

    # The observation is float32; float32(0.35) = 0.34999999. A small tolerance makes a
    # utilisation exactly on a threshold count as "on" it (hold), as in observation.Discretizer.
    _EPS = 1e-6

    def act(self, obs, info=None) -> int:
        util = float(obs[0])
        n = servers_from_obs(obs, self.cluster)
        if util > self.up + self._EPS and n < self.cluster.max_servers:
            return ACTION_UP
        if util < self.down - self._EPS and n > self.cluster.min_servers:
            return ACTION_DOWN
        return ACTION_HOLD

    def __repr__(self) -> str:
        return f"CPUThresholdPolicy(up={self.up}, down={self.down}, name={self.name!r})"


class StaticPolicy(BasePolicy):
    """Fixed capacity: starts at its size and holds all day.

    ``servers`` is one int, or a mapping scenario -> int (a capacity plan per known workload
    type; the harness tells the policy the scenario only to choose its *starting* size). If the
    env starts elsewhere, the policy moves one server per step towards its size, then holds.
    """

    def __init__(self, servers: int | Mapping[str, int], cluster: ClusterConfig | None = None,
                 name: str = "static"):
        self.cluster = cluster or ClusterConfig()
        if isinstance(servers, Mapping):
            self._by_scenario = {str(k): self._check(v) for k, v in servers.items()}
            self._fixed = None
        else:
            self._by_scenario = {}
            self._fixed = self._check(servers)
        self._target = self._fixed
        self.name = name

    def _check(self, n: Any) -> int:
        if isinstance(n, bool) or not isinstance(n, (numbers.Integral, np.integer)):
            raise ValueError(f"static size must be an int, got {n!r}")
        n = int(n)
        if not self.cluster.min_servers <= n <= self.cluster.max_servers:
            raise ValueError(f"static size {n} outside [{self.cluster.min_servers}, {self.cluster.max_servers}]")
        return n

    def size_for(self, scenario: str | None) -> int:
        if self._fixed is not None:
            return self._fixed
        if scenario not in self._by_scenario:
            raise ValueError(f"no static size for scenario {scenario!r}; known: {sorted(self._by_scenario)}")
        return self._by_scenario[scenario]

    def start_servers(self, scenario: str | None = None) -> int:
        return self.size_for(scenario)

    def reset(self, info=None) -> None:
        self._target = self.size_for((info or {}).get("scenario"))

    def act(self, obs, info=None) -> int:
        target = self._target if self._target is not None else self.size_for((info or {}).get("scenario"))
        n = servers_from_obs(obs, self.cluster)
        return ACTION_UP if n < target else ACTION_DOWN if n > target else ACTION_HOLD

    @property
    def sizes(self) -> dict[str, int] | int:
        return self._fixed if self._fixed is not None else dict(self._by_scenario)

    def __repr__(self) -> str:
        return f"StaticPolicy(servers={self.sizes!r}, name={self.name!r})"


class RandomPolicy(BasePolicy):
    """Uniform random actions. Re-seeded per episode from (seed, scenario, workload_seed), so its
    actions on a given evaluation trace do not depend on the order in which episodes are run."""

    def __init__(self, seed: int = 0, name: str = "random"):
        self.seed = int(seed)
        self.name = name
        self._rng = np.random.default_rng(self.seed)

    def reset(self, info=None) -> None:
        info = info or {}
        scen = zlib.crc32(str(info.get("scenario")).encode())
        ws = int(info.get("workload_seed") or 0)
        self._rng = np.random.default_rng([self.seed, scen, ws])

    def act(self, obs, info=None) -> int:
        return int(self._rng.integers(N_ACTIONS))


# --------------------------------------------------------------------------- fitting static sizes
def fit_static_servers(
    quantile: float = 0.95,
    scenarios: Iterable[str] = SCENARIOS,
    n_seeds: int = 20,
    *,
    cluster: ClusterConfig | None = None,
    workload: WorkloadConfig | None = None,
) -> int:
    """Smallest server count that covers ``quantile`` of the required counts on *training* traces.

    Traces are ``generate_workload(s, T + 1, k)`` for k = 0..n_seeds-1 (the env's trace length),
    pooled over ``scenarios``. All seeds are training seeds (< 2**30), so no evaluation trace is
    used. Returns ``ceil``-style quantile (numpy ``method="higher"``): an actual required count.
    """
    cluster = cluster or ClusterConfig()
    workload = workload or WorkloadConfig()
    q = _as_real("quantile", quantile)
    if not 0.0 < q <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], got {q}")
    scenarios = tuple(scenarios)
    if not scenarios or n_seeds < 1:
        raise ValueError("need at least one scenario and one seed")
    if n_seeds > EVAL_SEED_BASE:
        raise ValueError("n_seeds would reach the evaluation seed range")
    req = [
        required_servers(d, cluster)
        for sc in scenarios
        for k in range(int(n_seeds))
        for d in generate_workload(sc, workload.episode_length + 1, k, cluster=cluster, workload=workload)
    ]
    return int(np.quantile(np.asarray(req), q, method="higher"))


def fit_static_by_scenario(
    quantile: float = 0.95,
    scenarios: Iterable[str] = SCENARIOS,
    n_seeds: int = 20,
    *,
    cluster: ClusterConfig | None = None,
    workload: WorkloadConfig | None = None,
) -> dict[str, int]:
    """``fit_static_servers`` separately for each scenario (a per-workload capacity plan)."""
    return {sc: fit_static_servers(quantile, (sc,), n_seeds, cluster=cluster, workload=workload)
            for sc in scenarios}


def quantile_label(q: float) -> str:
    """0.95 -> 'p95', 0.9 -> 'p90', 1.0 -> 'p100'."""
    return f"p{int(round(q * 100))}" if math.isclose(q * 100, round(q * 100)) else f"p{q * 100:g}"


def make_baselines(project_cfg, *, per_scenario_static: bool = True,
                   fit_scenarios: Iterable[str] | None = None) -> dict[str, BasePolicy]:
    """The Module 5 baseline set from a ``config.ProjectConfig``.

    Returns {"threshold", "static_<p95>", "static_max" (or the fixed size), "random"}.
    The fitted static policy is sized per scenario (default) or pooled over ``fit_scenarios``
    (default: all scenarios not in ``env.exclude_scenarios``; use pooled for the unseen-workload
    test so the held-out scenario's traces are never used).
    """
    b, cl, wl = project_cfg.baselines, project_cfg.cluster, project_cfg.workload
    pols: dict[str, BasePolicy] = {}
    pols["threshold"] = CPUThresholdPolicy(b.threshold_up, b.threshold_down, cl)
    label = f"static_{quantile_label(b.static_quantile)}"
    if per_scenario_static:
        sizes = fit_static_by_scenario(b.static_quantile, SCENARIOS, b.static_fit_seeds, cluster=cl, workload=wl)
        pols[label] = StaticPolicy(sizes, cl, name=label)
    else:
        pool = tuple(fit_scenarios) if fit_scenarios is not None else tuple(
            s for s in SCENARIOS if s not in project_cfg.env.exclude_scenarios)
        n = fit_static_servers(b.static_quantile, pool, b.static_fit_seeds, cluster=cl, workload=wl)
        pols[label] = StaticPolicy(n, cl, name=label)
    fixed = {"max": cl.max_servers, "min": cl.min_servers}.get(b.static_servers, b.static_servers)
    fixed_name = f"static_{b.static_servers}" if isinstance(b.static_servers, str) else f"static_{fixed}"
    pols[fixed_name] = StaticPolicy(int(fixed), cl, name=fixed_name)
    pols["random"] = RandomPolicy(b.random_seed)
    return pols
