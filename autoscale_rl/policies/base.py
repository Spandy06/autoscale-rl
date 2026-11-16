"""Common policy interface (recommendation R1): baselines and learned agents expose the same calls,
so one evaluation harness measures all of them.

Module 5 of autoscale_rl. Original implementation.

Contract
--------
* ``act(obs, info) -> int`` returns an action in {0 scale down, 1 hold, 2 scale up}.
  ``obs`` is the env's 6-feature observation at decision step t; ``info`` is the dict the env
  returned with that observation (from ``reset`` at t = 0, from ``step`` afterwards). ``info``
  describes only the present (n_t, d_t and how n_t coped with d_t): it never contains future
  demand. The baselines in this package use the observation only.
* ``reset(info)`` is called once per episode, after ``env.reset``, with the reset ``info``
  (scenario label, workload seed, n_0, d_0). Stateless policies ignore it.
* ``start_servers(scenario)`` lets a policy request its initial server count (e.g. a static
  policy that should start at its fixed size). ``None`` means the env default
  (``required_servers(d_0)``). The harness passes it to ``env.reset(options=...)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from ..config import ClusterConfig


@runtime_checkable
class Policy(Protocol):
    name: str

    def reset(self, info: Mapping[str, Any] | None = None) -> None: ...

    def act(self, obs: np.ndarray, info: Mapping[str, Any] | None = None) -> int: ...


class BasePolicy(ABC):
    """Convenience base class: no-op ``reset``, ``start_servers`` = env default, callable."""

    name: str = "policy"

    def reset(self, info: Mapping[str, Any] | None = None) -> None:  # noqa: B027 (intentional no-op)
        return None

    def start_servers(self, scenario: str | None = None) -> int | None:
        return None

    @abstractmethod
    def act(self, obs: np.ndarray, info: Mapping[str, Any] | None = None) -> int: ...

    def __call__(self, obs: np.ndarray, info: Mapping[str, Any] | None = None) -> int:
        return self.act(obs, info)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def servers_from_obs(obs: np.ndarray, cluster: ClusterConfig) -> int:
    """Current server count n_t recovered exactly from ``obs[1] = n_t / N_max``."""
    return int(round(float(obs[1]) * cluster.max_servers))
