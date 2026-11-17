"""Generic training loop and training settings (Module 6 of autoscale_rl).

Original implementation. The episode loop in the reference repository
(rah-ds/Cloud-Autoscaling-using-RL @ 7b2eed4, ``train_q_learning``) was read; this one differs:
it passes ``terminated`` (not ``terminated or truncated``) to the learner, seeds the env once and
then draws varied training traces from the env's own RNG, logs E9-style per-episode statistics
from the env ``info`` (the reference read keys its env does not set), and runs periodic greedy
validation through the Module 5 evaluation harness.

Seeds
-----
* training traces: ``env.reset(seed=seed)`` once, then ``env.reset()``; the env samples a scenario
  and a workload seed in ``[0, 2**30)`` (Module 2 training range).
* validation traces: ``validation_seeds(n)`` = ``2**30 + 2**20 + i``. Disjoint from training seeds
  (< 2**30) and from the test seeds ``eval_seeds(n) = 2**30 + i`` used for every reported result
  (for n < 2**20). Learning curves and any model selection use validation seeds only.
* the learner's exploration RNG is its own (``QLearningAgent(seed=...)``).

Learner interface (``QLearningAgent`` now, the DQN in Module 7)::

    begin_episode(episode, n_episodes)                 # e.g. set epsilon
    explore_action(obs) -> int                         # behaviour policy
    observe(obs, action, reward, next_obs, terminated) -> float   # learn; |TD error| or loss
    end_episode()
    act(obs, info) -> int                              # greedy policy (Module 5 Policy)
"""

from __future__ import annotations

import copy
import numbers
import time
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluation import evaluate, summarize
from .workloads import EVAL_SEED_BASE, SCENARIOS

VALIDATION_SEED_OFFSET = 2**20


def validation_seeds(n: int) -> list[int]:
    """``n`` validation seeds: >= 2**30 (never training) and >= 2**30 + 2**20 (never test)."""
    if isinstance(n, bool) or not isinstance(n, (numbers.Integral, np.integer)) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    if n > VALIDATION_SEED_OFFSET:
        raise ValueError("too many validation seeds")
    return [EVAL_SEED_BASE + VALIDATION_SEED_OFFSET + i for i in range(int(n))]


def _check_nonneg_int(name: str, v: Any, minimum: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (numbers.Integral, np.integer)) or v < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {v!r}")
    return int(v)


@dataclass(frozen=True)
class TrainingConfig:
    """``training:`` section of configs/default.yaml (shared by Q-Learning and DQN).

    seeds: training seeds; each seeds the env's trace sampler and the agent's RNG (R5: >= 3).
    eval_every: greedy validation every this many episodes (0 = only before and after training).
    val_seeds_per_scenario: validation traces per scenario, ``validation_seeds(n)``.
    """

    seeds: tuple[int, ...] = (0, 1, 2)
    eval_every: int = 100
    val_seeds_per_scenario: int = 2

    def __post_init__(self) -> None:
        seeds = tuple(_check_nonneg_int("seed", s) for s in tuple(self.seeds))
        if not seeds:
            raise ValueError("training.seeds must not be empty")
        if len(set(seeds)) != len(seeds):
            raise ValueError("training.seeds must not repeat")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "eval_every", _check_nonneg_int("eval_every", self.eval_every))
        object.__setattr__(self, "val_seeds_per_scenario",
                           _check_nonneg_int("val_seeds_per_scenario", self.val_seeds_per_scenario, 1))

    @property
    def val_seeds(self) -> list[int]:
        return validation_seeds(self.val_seeds_per_scenario)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "TrainingConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown training keys: {sorted(unknown)}")
        if "seeds" in data:
            data["seeds"] = tuple(data["seeds"] or ())
        return cls(**data)

    def to_dict(self) -> dict:
        return {"seeds": list(self.seeds), "eval_every": self.eval_every,
                "val_seeds_per_scenario": self.val_seeds_per_scenario}


@dataclass
class TrainingResult:
    """``history``: one row per training episode. ``validation``: one row per validation point
    and scenario (plus ``scenario == "all"``), from the Module 5 ``summarize``."""

    agent: Any
    history: pd.DataFrame
    validation: pd.DataFrame
    seconds: float
    meta: dict = field(default_factory=dict)


VALIDATION_METRICS = ("return_env", "sla_pct", "dropped_pct", "mean_servers", "scaling_actions",
                      "over_pct", "mean_excess_servers", "mean_shortfall_servers")


def _validate(agent, env, scenarios, seeds, episode: int) -> pd.DataFrame:
    res = evaluate(agent, env, scenarios, seeds, policy_name=getattr(agent, "name", "agent"))
    s = summarize(res.episodes, metrics=list(VALIDATION_METRICS))
    s.insert(0, "episode", episode)
    return s


def train(
    agent,
    env,
    n_episodes: int,
    seed: int,
    *,
    eval_every: int = 100,
    val_seeds: Sequence[int] | None = None,
    val_scenarios: Sequence[str] | None = None,
    val_env=None,
    callback: Callable[[int, dict], None] | None = None,
) -> TrainingResult:
    """Train ``agent`` for ``n_episodes`` one-day episodes on varied training traces.

    Validation (greedy, no learning) runs on a *copy* of the env, so it never disturbs the
    training trace sequence: results are identical with and without validation (tested).
    It runs before training (episode 0), every ``eval_every`` episodes, and after the last one.
    ``val_seeds=[]`` disables validation.
    """
    n_episodes = _check_nonneg_int("n_episodes", n_episodes, 1)
    seed = _check_nonneg_int("seed", seed)
    val_seeds = validation_seeds(2) if val_seeds is None else list(val_seeds)
    val_scenarios = tuple(SCENARIOS if val_scenarios is None else val_scenarios)
    val_env = copy.deepcopy(env) if (val_env is None and val_seeds) else val_env
    check = getattr(agent, "check_compatible", None)
    if check is not None:
        check(env)

    rows, vals = [], []
    t0 = time.perf_counter()
    if val_seeds:
        vals.append(_validate(agent, val_env, val_scenarios, val_seeds, 0))
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        agent.begin_episode(ep, n_episodes)
        ret, td_sum, sla, servers, scaled, dropped, demand = 0.0, 0.0, 0, 0, 0, 0.0, 0.0
        steps, done = 0, False
        while not done:
            a = agent.explore_action(obs)
            next_obs, r, terminated, truncated, info = env.step(a)
            td_sum += agent.observe(obs, a, r, next_obs, terminated)
            out = info["outcome"]
            ret += r
            sla += int(out["sla_violation"])
            servers += out["servers"]
            scaled += int(info["scaled"])
            dropped += out["dropped"]
            demand += out["demand"]
            steps += 1
            obs = next_obs
            done = terminated or truncated
        agent.end_episode()
        row = {"episode": ep + 1, "scenario": info["scenario"], "workload_seed": info["workload_seed"],
               "return": ret, "epsilon": float(getattr(agent, "epsilon", np.nan)), "steps": steps,
               "sla_pct": 100.0 * sla / steps, "dropped_pct": 100.0 * dropped / demand if demand > 0 else 0.0,
               "mean_servers": servers / steps, "scaling_actions": scaled, "mean_abs_td": td_sum / steps}
        if hasattr(agent, "coverage"):
            row["states_visited"] = agent.coverage()["states_visited"]
        rows.append(row)
        if callback is not None:
            callback(ep + 1, row)
        last = ep + 1 == n_episodes
        if val_seeds and ((eval_every and (ep + 1) % eval_every == 0) or last):
            if not (vals and vals[-1]["episode"].iloc[0] == ep + 1):
                vals.append(_validate(agent, val_env, val_scenarios, val_seeds, ep + 1))
    seconds = time.perf_counter() - t0
    validation = pd.concat(vals, ignore_index=True) if vals else pd.DataFrame()
    meta = {"seed": seed, "n_episodes": n_episodes, "eval_every": eval_every,
            "val_seeds": list(val_seeds), "val_scenarios": list(val_scenarios), "seconds": seconds}
    return TrainingResult(agent, pd.DataFrame(rows), validation, seconds, meta)
