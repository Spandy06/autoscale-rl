"""Gymnasium environment for cloud autoscaling (Module 4 of autoscale_rl).

Original implementation. It composes the Module 2 workload generator, the Module 3 simulator
and reward, and the observation builder into a standard ``gymnasium.Env``.

Episode structure (T = workload.episode_length, 288 by default)
--------------------------------------------------------------
* reset: a demand trace d_0..d_T (T + 1 values, starting 00:00) is chosen; the initial
  server count n_0 is set (default: required_servers(d_0), i.e. the episode starts
  correctly sized); the first observation describes (n_0, d_0).
* step t = 0..T-1: the agent sees d_t and picks a_t; n_{t+1} = apply_action(n_t, a_t)
  serves d_{t+1}; reward r_t = compute_reward(outcome_{t+1}, a_t). This is exactly
  ``simulator.transition`` followed by ``reward.compute_reward``.
* After T steps ``truncated=True`` (time limit). ``terminated`` is always False: there is
  no terminal failure state in autoscaling.

So every episode has exactly T decisions and T rewards, and the agent never sees the demand
it is about to serve.

Trace selection at reset (``options``)
--------------------------------------
* none                       -> training trace from ``sample_training_workload`` using the
                                env's seeded RNG, honouring ``exclude_scenarios``
* {"scenario", "workload_seed"} -> ``generate_workload(scenario, T + 1, workload_seed)``
                                (evaluation; use ``workloads.eval_seeds``)
* {"demand": array}          -> a caller-supplied trace of length >= 2 (e.g. a real trace)
* {"initial_servers": int}   -> overrides the initial server count for this episode
"""

from __future__ import annotations

import numbers
from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import ClusterConfig, WorkloadConfig
from .env_config import INITIAL_SERVER_MODES, EnvConfig, load_env_config  # re-exported (moved in Module 5)
from .observation import OBS_DIM, build_observation, observation_bounds
from .reward import RewardConfig, compute_reward, reward_preset
from .simulator import (
    ACTION_NAMES,
    N_ACTIONS,
    SimulatorConfig,
    required_servers,
    simulate_step,
    transition,
    validate_action,
)
from .workloads import generate_workload, sample_training_workload

__all__ = ["CloudAutoscalingEnv", "EnvConfig", "INITIAL_SERVER_MODES", "env_from_config", "load_env_config", "make_env"]

class CloudAutoscalingEnv(gym.Env):
    """Simulated autoscaling MDP. Actions: 0 scale down, 1 hold, 2 scale up (+/-1 server)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_cfg: EnvConfig | None = None,
        *,
        cluster: ClusterConfig | None = None,
        workload: WorkloadConfig | None = None,
        sim_cfg: SimulatorConfig | None = None,
        reward_cfg: RewardConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = env_cfg or EnvConfig()
        self.cluster = cluster or ClusterConfig()
        self.workload = workload or WorkloadConfig()
        self.sim_cfg = sim_cfg or SimulatorConfig()
        self.reward_cfg = reward_cfg or reward_preset(self.cfg.reward_preset)
        self.obs_cfg = self.cfg.observation
        if self.sim_cfg.over_util >= self.cluster.sla_util:
            raise ValueError("over_util must be below sla_util")
        init = self.cfg.initial_servers
        if not isinstance(init, str) and not self.cluster.min_servers <= int(init) <= self.cluster.max_servers:
            raise ValueError(f"initial_servers={init} outside cluster bounds")

        low, high = observation_bounds(self.cluster, self.obs_cfg)
        self.observation_space = spaces.Box(low=low, high=high, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._demand: np.ndarray | None = None
        self._t = 0
        self._n = self.cluster.min_servers
        self._scenario: str | None = None
        self._workload_seed: int | None = None
        self._done = True

    # ------------------------------------------------------------------ properties
    @property
    def horizon(self) -> int:
        """Number of decisions in the current episode (T)."""
        return 0 if self._demand is None else len(self._demand) - 1

    @property
    def servers(self) -> int:
        return self._n

    @property
    def t(self) -> int:
        return self._t

    @property
    def demand_trace(self) -> np.ndarray:
        if self._demand is None:
            raise RuntimeError("call reset() first")
        return self._demand.copy()

    # ------------------------------------------------------------------ helpers
    def _initial_servers(self, override: Any) -> int:
        mode = self.cfg.initial_servers if override is None else override
        if mode == "required":
            return required_servers(float(self._demand[0]), self.cluster)
        if mode == "min":
            return self.cluster.min_servers
        if mode == "max":
            return self.cluster.max_servers
        if isinstance(mode, bool) or not isinstance(mode, (numbers.Integral, np.integer)):
            raise ValueError(f"invalid initial_servers {mode!r}")
        n = int(mode)
        if not self.cluster.min_servers <= n <= self.cluster.max_servers:
            raise ValueError(f"initial_servers={n} outside cluster bounds")
        return n

    def _obs(self) -> np.ndarray:
        prev = None if self._t == 0 else float(self._demand[self._t - 1])
        return build_observation(
            self._n, float(self._demand[self._t]), prev, self._t, self.cluster, self.workload, self.obs_cfg
        )

    def _choose_trace(self, options: Mapping[str, Any]) -> None:
        T = self.workload.episode_length
        if "demand" in options:
            d = np.asarray(options["demand"], dtype=np.float64)
            if d.ndim != 1 or len(d) < 2 or not np.all(np.isfinite(d)) or np.any(d < 0):
                raise ValueError("options['demand'] must be a 1-D finite non-negative array of length >= 2")
            self._demand, self._scenario, self._workload_seed = d.copy(), options.get("scenario", "custom"), None
        elif "scenario" in options or "workload_seed" in options:
            if "scenario" not in options or "workload_seed" not in options:
                raise ValueError("pass both 'scenario' and 'workload_seed'")
            sc, k = options["scenario"], options["workload_seed"]
            self._demand = generate_workload(sc, T + 1, k, cluster=self.cluster, workload=self.workload)
            self._scenario, self._workload_seed = sc, int(k)
        else:
            s = sample_training_workload(
                self.np_random, length=T + 1, cluster=self.cluster, workload=self.workload,
                exclude=self.cfg.exclude_scenarios,
            )
            self._demand, self._scenario, self._workload_seed = s.demand, s.scenario, int(s.seed)

    def _base_info(self) -> dict:
        return {"t": self._t, "scenario": self._scenario, "workload_seed": self._workload_seed,
                "servers": self._n, "demand": float(self._demand[self._t])}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None):
        super().reset(seed=seed)
        options = dict(options or {})
        unknown = set(options) - {"demand", "scenario", "workload_seed", "initial_servers"}
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        self._choose_trace(options)
        self._t = 0
        self._n = self._initial_servers(options.get("initial_servers"))
        self._done = False
        outcome = simulate_step(self._n, float(self._demand[0]), self.cluster, self.sim_cfg)
        info = self._base_info()
        info["outcome"] = outcome.as_dict()   # how n_0 copes with d_0 (not rewarded)
        return self._obs(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        a = validate_action(action)
        prev_n = self._n
        next_d = float(self._demand[self._t + 1])
        self._n, outcome = transition(prev_n, a, next_d, self.cluster, self.sim_cfg)
        reward, breakdown = compute_reward(outcome, a, self.reward_cfg)
        self._t += 1
        truncated = self._t >= self.horizon
        self._done = truncated
        info = self._base_info()
        info.update(
            action=a,
            action_name=ACTION_NAMES[a],
            prev_servers=prev_n,
            scaled=self._n != prev_n,          # actual change (for the scaling-actions metric)
            outcome=outcome.as_dict(),
            reward_terms=breakdown,
        )
        return self._obs(), float(reward), False, truncated, info


def env_from_config(
    project_cfg,
    reward_preset_name: str | None = None,
    exclude_scenarios: tuple[str, ...] | list[str] | None = None,
    **overrides: Any,
) -> CloudAutoscalingEnv:
    """Build the env from a ``config.ProjectConfig`` (cluster, workload, simulator, reward presets
    and env sections), optionally overriding ``env`` keys. The reward weights come from the
    project's ``reward.presets``, so a YAML edit of a preset's weights reaches the env."""
    cfg = project_cfg.env.to_dict()
    if reward_preset_name is not None:
        cfg["reward_preset"] = reward_preset_name
    if exclude_scenarios is not None:
        cfg["exclude_scenarios"] = list(exclude_scenarios)
    cfg.update(overrides)
    env_cfg = EnvConfig.from_dict(cfg)
    return CloudAutoscalingEnv(
        env_cfg,
        cluster=project_cfg.cluster,
        workload=project_cfg.workload,
        sim_cfg=project_cfg.simulator,
        reward_cfg=project_cfg.reward.get(env_cfg.reward_preset),
    )


def make_env(
    reward_preset_name: str | None = None,
    exclude_scenarios: tuple[str, ...] | list[str] | None = None,
    config_path: str | Path | None = None,
    **overrides: Any,
) -> CloudAutoscalingEnv:
    """Convenience constructor from a project YAML (default: configs/default.yaml) with overrides.

    Module 5: reads *all* sections via ``config.load_config`` (Module 4 read only ``env`` and
    ``simulator`` and always used the default cluster/workload)."""
    from .config import DEFAULT_CONFIG_YAML, ProjectConfig, load_config

    if config_path is None:
        project_cfg = load_config(DEFAULT_CONFIG_YAML) if DEFAULT_CONFIG_YAML.exists() else ProjectConfig()
    else:
        project_cfg = load_config(config_path)
    return env_from_config(project_cfg, reward_preset_name, exclude_scenarios, **overrides)
