"""Tabular Q-Learning agent (Module 6 of autoscale_rl).

Adapted from rah-ds/Cloud-Autoscaling-using-RL (MIT License, Copyright (c) 2025 rah-ds)
@ 7b2eed4, ``src/agent/q_learning_agent.py::QLearningAgent``. Kept from the source: a Q-table
with one row per discrete state and one column per action, the update
Q(s,a) <- Q(s,a) + alpha [target - Q(s,a)], epsilon-greedy exploration with a decaying epsilon,
save/load, and extracting the greedy policy from the table. Changed:

* **Truncation bootstraps.** The source sets ``done = terminated or truncated`` and uses
  target = r when done. Our env never terminates; the 288-step day is a time limit, so the
  target at the last step is still r + gamma max_a' Q(s', a') (Module 4 decision). Only
  ``terminated=True`` drops the bootstrap term.
* **State.** The source indexes the table with the env's 3 integer buckets. Here the state is
  ``observation.Discretizer`` applied to the same continuous observation the DQN will see (R3):
  one flat index in [0, n_states), 360 states by default.
* **Randomness.** The source calls ``np.random.seed`` (global state). This agent owns a
  ``np.random.default_rng(seed)``; nothing touches NumPy's global RNG.
* **Epsilon schedule.** Linear in the episode index (start -> end over a fraction of the run)
  instead of multiplicative decay per episode, so the schedule does not depend on how many
  episodes are run and is stated in the config.
* **Greedy action.** Ties are broken hold > scale up > scale down (not lowest index, which would
  prefer scale down), and actions never tried in a state are skipped; a never-visited state
  holds. With Q initialised to 0 and every reward <= 0, plain argmax would otherwise pick an
  untried action in a rarely seen state.
* **Persistence.** ``.npz`` + JSON (no pickle), with a check that the discretiser matches.
* **Policy interface.** ``act(obs, info)`` is the greedy policy (Module 5 ``BasePolicy``), so the
  evaluation harness scores the agent exactly like the baselines.

This module does not import gymnasium or torch (the config loads ``QLearningConfig`` from here).
"""

from __future__ import annotations

import json
import numbers
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..config import ClusterConfig
from ..observation import Discretizer, ObservationConfig
from ..policies.base import BasePolicy
from ..simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, N_ACTIONS, _as_real, validate_action

# Tie-break / fallback order for the greedy action: hold first (a safe default), then scale up
# (under-provisioning costs more than idle capacity under the balanced preset), then scale down.
GREEDY_PREFERENCE = (ACTION_HOLD, ACTION_UP, ACTION_DOWN)
_FORMAT_VERSION = 1


@dataclass(frozen=True)
class QLearningConfig:
    """``q_learning:`` section of configs/default.yaml.

    alpha: constant learning rate in (0, 1].
    gamma: discount factor in [0, 1).
    epsilon_start / epsilon_end: exploration rate at the first episode / after the decay.
    epsilon_decay_fraction: fraction of ``n_episodes`` over which epsilon falls linearly.
    n_episodes: training episodes (one simulated day each).
    q_init: initial Q value (0 is optimistic, since every reward is <= 0).
    """

    alpha: float = 0.1
    gamma: float = 0.90
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    n_episodes: int = 3000
    q_init: float = 0.0

    def __post_init__(self) -> None:
        a = _as_real("alpha", self.alpha)
        g = _as_real("gamma", self.gamma)
        es = _as_real("epsilon_start", self.epsilon_start)
        ee = _as_real("epsilon_end", self.epsilon_end)
        fr = _as_real("epsilon_decay_fraction", self.epsilon_decay_fraction)
        qi = _as_real("q_init", self.q_init)
        if not 0.0 < a <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {a}")
        if not 0.0 <= g < 1.0:
            raise ValueError(f"gamma must be in [0, 1), got {g}")
        if not 0.0 <= ee <= es <= 1.0:
            raise ValueError(f"need 0 <= epsilon_end <= epsilon_start <= 1, got {ee}, {es}")
        if not 0.0 < fr <= 1.0:
            raise ValueError(f"epsilon_decay_fraction must be in (0, 1], got {fr}")
        n = self.n_episodes
        if isinstance(n, bool) or not isinstance(n, (numbers.Integral, np.integer)) or n < 1:
            raise ValueError(f"n_episodes must be a positive int, got {n!r}")
        for name, v in (("alpha", a), ("gamma", g), ("epsilon_start", es), ("epsilon_end", ee),
                        ("epsilon_decay_fraction", fr), ("q_init", qi), ("n_episodes", int(n))):
            object.__setattr__(self, name, v)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "QLearningConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown q_learning keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def linear_epsilon(episode: int, n_episodes: int, start: float, end: float, decay_fraction: float) -> float:
    """Epsilon for 0-based ``episode``: ``start`` at episode 0, falling linearly to ``end`` at
    episode ``round(decay_fraction * n_episodes)`` and constant afterwards."""
    if n_episodes < 1 or episode < 0:
        raise ValueError("need n_episodes >= 1 and episode >= 0")
    decay_episodes = max(1, int(round(decay_fraction * n_episodes)))
    frac = min(1.0, episode / decay_episodes)
    return float(start + (end - start) * frac)


class QLearningAgent(BasePolicy):
    """Tabular Q-Learning on the discretised observation.

    Learner interface used by ``training.train`` (shared with the Module 7 DQN):
    ``begin_episode(episode, n_episodes)``, ``explore_action(obs)``,
    ``observe(obs, action, reward, next_obs, terminated) -> |TD error|``.
    Policy interface used by ``evaluation.evaluate``: ``act(obs, info)`` (greedy), ``reset(info)``.
    """

    def __init__(
        self,
        cluster: ClusterConfig | None = None,
        obs_cfg: ObservationConfig | None = None,
        cfg: QLearningConfig | None = None,
        seed: int = 0,
        name: str = "q_learning",
    ) -> None:
        self.cluster = cluster or ClusterConfig()
        self.obs_cfg = obs_cfg or ObservationConfig()
        self.cfg = cfg or QLearningConfig()
        self.discretizer = Discretizer(self.cluster, self.obs_cfg)
        self.n_states = self.discretizer.n_states
        self.n_actions = N_ACTIONS
        self.q = np.full((self.n_states, N_ACTIONS), self.cfg.q_init, dtype=np.float64)
        self.visits = np.zeros((self.n_states, N_ACTIONS), dtype=np.int64)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.epsilon = self.cfg.epsilon_start
        self.episodes_trained = 0
        self.name = name

    @classmethod
    def for_env(cls, env, cfg: QLearningConfig | None = None, seed: int = 0, name: str = "q_learning"):
        """Agent whose discretiser matches ``env`` (its cluster and observation settings)."""
        return cls(env.cluster, env.obs_cfg, cfg, seed, name)

    # ------------------------------------------------------------------ state and actions
    def state(self, obs) -> int:
        return self.discretizer(obs)

    def greedy_action_for_state(self, s: int) -> int:
        """argmax_a Q(s, a) over actions tried in s; ties hold > up > down; unvisited s -> hold."""
        tried = self.visits[s] > 0
        if not tried.any():
            return ACTION_HOLD
        best, best_q = ACTION_HOLD, -np.inf
        for a in GREEDY_PREFERENCE:  # strict '>' keeps the earlier (preferred) action on ties
            if tried[a] and self.q[s, a] > best_q:
                best, best_q = a, self.q[s, a]
        return best

    def greedy_policy(self) -> np.ndarray:
        """Greedy action for every state, shape ``discretizer.shape``."""
        acts = np.array([self.greedy_action_for_state(s) for s in range(self.n_states)])
        return acts.reshape(self.discretizer.shape)

    def act(self, obs, info=None) -> int:
        return self.greedy_action_for_state(self.state(obs))

    # ------------------------------------------------------------------ learning
    def begin_episode(self, episode: int, n_episodes: int) -> None:
        c = self.cfg
        self.epsilon = linear_epsilon(episode, n_episodes, c.epsilon_start, c.epsilon_end, c.epsilon_decay_fraction)

    def explore_action(self, obs) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.act(obs)

    def update(self, s: int, a: int, r: float, s_next: int, terminated: bool) -> float:
        """One Q-Learning update; returns the TD error (target - Q(s, a)) before the update.

        target = r                                   if terminated
               = r + gamma * max_a' Q(s_next, a')    otherwise (including truncation)
        """
        a = validate_action(a)
        target = float(r) if terminated else float(r) + self.cfg.gamma * float(self.q[s_next].max())
        td = target - self.q[s, a]
        self.q[s, a] += self.cfg.alpha * td
        self.visits[s, a] += 1
        return float(td)

    def observe(self, obs, action, reward, next_obs, terminated: bool) -> float:
        return abs(self.update(self.state(obs), action, reward, self.state(next_obs), terminated))

    def end_episode(self) -> None:
        self.episodes_trained += 1

    # ------------------------------------------------------------------ diagnostics
    def coverage(self) -> dict[str, float]:
        visited = self.visits.sum(axis=1) > 0
        return {
            "states_visited": int(visited.sum()),
            "n_states": int(self.n_states),
            "state_actions_tried": int((self.visits > 0).sum()),
            "fully_tried_states": int((self.visits > 0).all(axis=1).sum()),
        }

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        """Write ``q_table.npz`` (q, visits) and ``agent.json`` (settings) into ``directory``."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "q_table.npz", q=self.q, visits=self.visits)
        meta = {
            "format_version": _FORMAT_VERSION,
            "agent": "QLearningAgent",
            "name": self.name,
            "seed": self.seed,
            "epsilon": self.epsilon,
            "episodes_trained": self.episodes_trained,
            "q_learning": self.cfg.to_dict(),
            "cluster": asdict(self.cluster),
            "observation": self.obs_cfg.to_dict(),
            "discretizer_shape": list(self.discretizer.shape),
        }
        (d / "agent.json").write_text(json.dumps(meta, indent=2))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "QLearningAgent":
        d = Path(directory)
        meta = json.loads((d / "agent.json").read_text())
        if meta.get("format_version") != _FORMAT_VERSION or meta.get("agent") != "QLearningAgent":
            raise ValueError(f"{d}: not a QLearningAgent save (format {meta.get('format_version')})")
        agent = cls(ClusterConfig(**meta["cluster"]), ObservationConfig.from_dict(meta["observation"]),
                    QLearningConfig.from_dict(meta["q_learning"]), meta["seed"], meta["name"])
        if list(agent.discretizer.shape) != meta["discretizer_shape"]:
            raise ValueError(f"{d}: discretiser shape {meta['discretizer_shape']} does not match "
                             f"{list(agent.discretizer.shape)}")
        with np.load(d / "q_table.npz") as z:
            q, visits = z["q"], z["visits"]
        if q.shape != agent.q.shape or visits.shape != agent.visits.shape:
            raise ValueError(f"{d}: Q-table shape {q.shape} does not match {agent.q.shape}")
        agent.q, agent.visits = q.astype(np.float64), visits.astype(np.int64)
        agent.epsilon = float(meta["epsilon"])
        agent.episodes_trained = int(meta["episodes_trained"])
        return agent

    def check_compatible(self, env) -> None:
        """Raise if ``env``'s cluster or observation settings differ from the agent's."""
        if env.cluster != self.cluster or env.obs_cfg != self.obs_cfg:
            raise ValueError("agent was built for a different cluster/observation configuration")

    def __repr__(self) -> str:
        return (f"QLearningAgent(n_states={self.n_states}, alpha={self.cfg.alpha}, gamma={self.cfg.gamma}, "
                f"episodes_trained={self.episodes_trained}, name={self.name!r})")
