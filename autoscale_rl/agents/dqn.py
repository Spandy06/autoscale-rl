"""Deep Q-Network agent on the continuous observation (Module 7 of autoscale_rl).

Adapted from rah-ds/Cloud-Autoscaling-using-RL (MIT License, Copyright (c) 2025 rah-ds) @ 7b2eed4,
``src/agent/deep_rl_agents.py``: ``QNetwork``, ``ReplayBuffer`` and ``DQNAgent``. Kept from the
source: an MLP Q-network (Linear-ReLU blocks, one output per action), uniform experience replay, a
target network refreshed by a hard copy every N gradient steps, the target
r + gamma (1 - d) max_a' Q_target(s', a'), Adam, gradient-norm clipping, epsilon-greedy
exploration, and saving the network's ``state_dict``. Changed:

* **Truncation bootstraps.** The source stores ``done = terminated or truncated``, so the 288-step
  time limit would cut the bootstrap. Here the buffer stores ``terminated`` only (always False in
  our env), the same rule as the Q-Learning agent (Module 4/6 decision).
* **Learner interface.** ``begin_episode / explore_action / observe / end_episode / act`` so the
  Module 6 ``training.train`` loop and the Module 5 harness run it unchanged.
* **Input.** The 6-feature continuous observation (R3), not the source env's 3 integer buckets.
* **Randomness.** The source calls ``np.random.seed``, ``random.seed`` and ``torch.manual_seed``
  (all global). Here weights are initialised inside ``torch.random.fork_rng`` from the agent seed
  and exploration and replay sampling use the agent's own ``np.random.default_rng(seed)``;
  no global RNG is changed.
* **Replay buffer.** Pre-allocated NumPy ring arrays, sampled with replacement through the agent's
  RNG (the source uses a ``deque`` and ``random.sample``).
* **Training schedule.** ``learning_starts`` warm-up and one gradient step every ``train_every``
  env steps (the source trains on every step from the first full batch); Huber loss by default
  (the source uses MSE); hidden sizes, lr, gamma, etc. come from the ``dqn:`` config section.
* **Epsilon.** Linear over episodes (``linear_epsilon``, shared with Q-Learning) instead of a
  multiplicative per-episode decay.
* **Device.** CPU only (the source auto-selects CUDA / MPS), for reproducible results.
* **Greedy ties.** ``act`` breaks exact ties hold > scale up > scale down (as Q-Learning).
* **Persistence.** ``q_network.pt`` (state_dict, loaded with ``weights_only=True``) + ``agent.json``
  (settings, checked on load); the source pickles a checkpoint dict including the optimizer.
  A loaded agent is for evaluation: the optimizer and buffer are not saved.

torch is imported by this module; ``agents/__init__.py`` loads it lazily so ``load_config`` and the
Q-Learning agent never import torch.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import ClusterConfig
from ..observation import OBS_DIM, ObservationConfig
from ..policies.base import BasePolicy
from ..simulator import N_ACTIONS, validate_action
from .dqn_config import DQNConfig
from .q_learning import GREEDY_PREFERENCE, linear_epsilon

_FORMAT_VERSION = 1


class QNetwork(nn.Module):
    """MLP: obs (OBS_DIM) -> [Linear -> ReLU] x len(hidden) -> Linear -> Q-values (n_actions)."""

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = obs_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """FIFO ring buffer of (obs, action, reward, next_obs, terminated); uniform sampling."""

    def __init__(self, capacity: int, obs_dim: int = OBS_DIM):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(self, obs, action: int, reward: float, next_obs, terminated: bool) -> None:
        i = self._next
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = float(bool(terminated))
        self._next = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = rng.integers(0, self._size, size=int(batch_size))
        return (self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.terminated[idx])


class DQNAgent(BasePolicy):
    """DQN with experience replay and a hard-updated target network, on the continuous observation.

    Learner interface (``training.train``): ``begin_episode``, ``explore_action``,
    ``observe(...) -> mean |TD error| of the latest gradient step`` (0 before the first one),
    ``end_episode``. Policy interface (``evaluation.evaluate``): greedy ``act(obs, info)``.
    """

    def __init__(
        self,
        cluster: ClusterConfig | None = None,
        obs_cfg: ObservationConfig | None = None,
        cfg: DQNConfig | None = None,
        seed: int = 0,
        name: str = "dqn",
    ) -> None:
        self.cluster = cluster or ClusterConfig()
        self.obs_cfg = obs_cfg or ObservationConfig()
        self.cfg = cfg or DQNConfig()
        self.seed = int(seed)
        self.name = name
        self.n_actions = N_ACTIONS
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.q_net = QNetwork(OBS_DIM, N_ACTIONS, self.cfg.hidden_sizes)
        self.target_net = copy.deepcopy(self.q_net)
        for p in self.target_net.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)
        self.buffer = ReplayBuffer(self.cfg.buffer_size)
        self.rng = np.random.default_rng(self.seed)
        self.epsilon = self.cfg.epsilon_start
        self.episodes_trained = 0
        self.env_steps = 0
        self.grad_steps = 0
        self.last_abs_td = 0.0
        self.last_loss = float("nan")

    @classmethod
    def for_env(cls, env, cfg: DQNConfig | None = None, seed: int = 0, name: str = "dqn") -> "DQNAgent":
        return cls(env.cluster, env.obs_cfg, cfg, seed, name)

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.q_net.parameters()))

    # ------------------------------------------------------------------ acting
    def q_values(self, obs) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(1, OBS_DIM)
        with torch.no_grad():
            return self.q_net(x)[0].numpy().astype(np.float64)

    def act(self, obs, info=None) -> int:
        q = self.q_values(obs)
        best = q.max()
        for a in GREEDY_PREFERENCE:   # exact ties (e.g. identical outputs) -> hold > up > down
            if q[a] == best:
                return int(a)
        return int(np.argmax(q))      # unreachable unless q has NaN

    def begin_episode(self, episode: int, n_episodes: int) -> None:
        c = self.cfg
        self.epsilon = linear_epsilon(episode, n_episodes, c.epsilon_start, c.epsilon_end, c.epsilon_decay_fraction)

    def explore_action(self, obs) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.act(obs)

    # ------------------------------------------------------------------ learning
    def td_target(self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        """r + gamma * (1 - terminated) * max_a' Q_target(s', a').  Truncation is not termination."""
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
        return rewards + self.cfg.gamma * (1.0 - terminated) * next_q

    def learn_step(self) -> float:
        """One gradient step on a replay minibatch; returns the mean |TD error| before the step."""
        o, a, r, no, d = self.buffer.sample(self.cfg.batch_size, self.rng)
        o, no = torch.from_numpy(o), torch.from_numpy(no)
        a, r, d = torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(d)
        q = self.q_net(o).gather(1, a.unsqueeze(1)).squeeze(1)
        target = self.td_target(r, no, d)
        loss = F.smooth_l1_loss(q, target) if self.cfg.loss == "huber" else F.mse_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.grad_steps += 1
        if self.grad_steps % self.cfg.target_update_every == 0:
            self.sync_target()
        self.last_loss = float(loss.item())
        self.last_abs_td = float((target - q.detach()).abs().mean().item())
        return self.last_abs_td

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    def observe(self, obs, action, reward, next_obs, terminated: bool) -> float:
        a = validate_action(action)
        self.buffer.push(obs, a, float(reward), next_obs, bool(terminated))
        self.env_steps += 1
        c = self.cfg
        if (self.env_steps >= c.learning_starts and self.env_steps % c.train_every == 0
                and len(self.buffer) >= c.batch_size):
            self.learn_step()
        return self.last_abs_td

    def end_episode(self) -> None:
        self.episodes_trained += 1

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        """Write ``q_network.pt`` (online network state_dict) and ``agent.json`` into ``directory``."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), d / "q_network.pt")
        meta = {
            "format_version": _FORMAT_VERSION, "agent": "DQNAgent", "name": self.name, "seed": self.seed,
            "epsilon": self.epsilon, "episodes_trained": self.episodes_trained, "env_steps": self.env_steps,
            "grad_steps": self.grad_steps, "dqn": self.cfg.to_dict(), "cluster": asdict(self.cluster),
            "observation": self.obs_cfg.to_dict(), "obs_dim": OBS_DIM, "n_actions": N_ACTIONS,
        }
        (d / "agent.json").write_text(json.dumps(meta, indent=2))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "DQNAgent":
        d = Path(directory)
        meta = json.loads((d / "agent.json").read_text())
        if meta.get("format_version") != _FORMAT_VERSION or meta.get("agent") != "DQNAgent":
            raise ValueError(f"{d}: not a DQNAgent save (format {meta.get('format_version')})")
        if meta.get("obs_dim") != OBS_DIM or meta.get("n_actions") != N_ACTIONS:
            raise ValueError(f"{d}: saved for obs_dim={meta.get('obs_dim')}, n_actions={meta.get('n_actions')}")
        agent = cls(ClusterConfig(**meta["cluster"]), ObservationConfig.from_dict(meta["observation"]),
                    DQNConfig.from_dict(meta["dqn"]), meta["seed"], meta["name"])
        state = torch.load(d / "q_network.pt", map_location="cpu", weights_only=True)
        try:
            agent.q_net.load_state_dict(state)
        except RuntimeError as e:
            raise ValueError(f"{d}: network weights do not match hidden_sizes {agent.cfg.hidden_sizes}") from e
        agent.sync_target()
        agent.epsilon = float(meta["epsilon"])
        agent.episodes_trained = int(meta["episodes_trained"])
        agent.env_steps = int(meta.get("env_steps", 0))
        agent.grad_steps = int(meta.get("grad_steps", 0))
        return agent

    def check_compatible(self, env) -> None:
        """Raise if ``env``'s cluster or observation settings differ from the agent's."""
        if env.cluster != self.cluster or env.obs_cfg != self.obs_cfg:
            raise ValueError("agent was built for a different cluster/observation configuration")

    def __repr__(self) -> str:
        return (f"DQNAgent(hidden={self.cfg.hidden_sizes}, lr={self.cfg.lr}, gamma={self.cfg.gamma}, "
                f"episodes_trained={self.episodes_trained}, name={self.name!r})")
