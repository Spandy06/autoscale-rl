"""``dqn:`` section of configs/default.yaml (Module 7 of autoscale_rl).

Kept in its own module, free of torch, so ``config.load_config`` can validate the section without
importing torch (the agent itself, ``agents/dqn.py``, imports torch). Original code.
"""

from __future__ import annotations

import numbers
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np

from ..simulator import _as_real

LOSSES = ("huber", "mse")


def _check_int(name: str, v: Any, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (numbers.Integral, np.integer)) or v < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {v!r}")
    return int(v)


@dataclass(frozen=True)
class DQNConfig:
    """DQN hyper-parameters.

    hidden_sizes: widths of the hidden ReLU layers of the Q-network (input 6, output 3).
    lr: Adam learning rate.
    gamma: discount factor in [0, 1).
    batch_size: transitions per gradient step.
    buffer_size: replay capacity in transitions (oldest dropped first).
    learning_starts: env steps collected before the first gradient step.
    train_every: one gradient step every this many env steps.
    target_update_every: hard copy online -> target network every this many gradient steps.
    loss: "huber" (smooth L1, delta 1) or "mse".
    grad_clip: max global gradient norm (0 = no clipping).
    epsilon_start / epsilon_end / epsilon_decay_fraction: linear schedule over episodes,
        the same ``linear_epsilon`` the Q-Learning agent uses.
    n_episodes: training episodes (one simulated day each).
    """

    hidden_sizes: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    gamma: float = 0.90
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    train_every: int = 4
    target_update_every: int = 250
    loss: str = "huber"
    grad_clip: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.5
    n_episodes: int = 600

    def __post_init__(self) -> None:
        hs = tuple(self.hidden_sizes)
        if not hs:
            raise ValueError("hidden_sizes must not be empty")
        hs = tuple(_check_int("hidden_sizes", h, 1) for h in hs)
        lr = _as_real("lr", self.lr)
        g = _as_real("gamma", self.gamma)
        gc = _as_real("grad_clip", self.grad_clip)
        es = _as_real("epsilon_start", self.epsilon_start)
        ee = _as_real("epsilon_end", self.epsilon_end)
        fr = _as_real("epsilon_decay_fraction", self.epsilon_decay_fraction)
        if not lr > 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if not 0.0 <= g < 1.0:
            raise ValueError(f"gamma must be in [0, 1), got {g}")
        if gc < 0:
            raise ValueError(f"grad_clip must be >= 0, got {gc}")
        if not 0.0 <= ee <= es <= 1.0:
            raise ValueError(f"need 0 <= epsilon_end <= epsilon_start <= 1, got {ee}, {es}")
        if not 0.0 < fr <= 1.0:
            raise ValueError(f"epsilon_decay_fraction must be in (0, 1], got {fr}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        bs = _check_int("batch_size", self.batch_size, 1)
        buf = _check_int("buffer_size", self.buffer_size, 1)
        if buf < bs:
            raise ValueError("buffer_size must be >= batch_size")
        values = {
            "hidden_sizes": hs, "lr": lr, "gamma": g, "batch_size": bs, "buffer_size": buf,
            "learning_starts": _check_int("learning_starts", self.learning_starts, 0),
            "train_every": _check_int("train_every", self.train_every, 1),
            "target_update_every": _check_int("target_update_every", self.target_update_every, 1),
            "grad_clip": gc, "epsilon_start": es, "epsilon_end": ee, "epsilon_decay_fraction": fr,
            "n_episodes": _check_int("n_episodes", self.n_episodes, 1),
        }
        for k, v in values.items():
            object.__setattr__(self, k, v)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DQNConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown dqn keys: {sorted(unknown)}")
        if "hidden_sizes" in data:
            hs = data["hidden_sizes"]
            if isinstance(hs, (str, bytes)) or not hasattr(hs, "__iter__"):
                raise ValueError(f"hidden_sizes must be a list of ints, got {hs!r}")
            data["hidden_sizes"] = tuple(hs)
        return cls(**data)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d
