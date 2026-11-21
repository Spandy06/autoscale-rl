"""Module 12 extras: a milder cost-leaning reward and a larger change penalty (analysis helpers).

Two extra trainings of the same agents, same seeds and hyper-parameters, run from
``configs/experiments_extras.yaml`` with ``configs/extras.yaml`` (default.yaml + two presets):

* ``cost_leaning``  lambda = w_sla = w_drop = 0.5: between cost_focused (0.25, which collapses to
  under-serving) and balanced (1). Question: does a milder cost-leaning reward give a usable policy?
* ``balanced_chg``  balanced with w_chg = 0.2 instead of 0.05. Question: does a larger change penalty
  reduce the share of scaling actions undone on the next step (about 50 % for Q-Learning), and at what
  cost in return, SLA violations and servers?

Scoring under any preset without re-running a rollout
-----------------------------------------------------
The reward is linear in per-step quantities whose episode sums are logged by the evaluation harness:

    R(w) = - w_cost * server_steps / N_max - w_sla * sla_steps - w_over * over_steps
           - w_chg * (scaling_actions + futile_requests) - w_drop * D,     D = sum_t dropped_t / D_max

(``scaling_actions + futile_requests`` = steps whose action was not 'hold', which is what the change term
counts). D is not logged, but it follows from the stored balanced return. ``rescore`` therefore gives
every policy's return under any weights; ``rescore_check`` verifies it against the stored returns of the
other two study presets (all episodes) and against ``return_env`` of the extras' own episodes.

Light import (numpy, pandas). Original implementation.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .experiments import paired_difference, per_trace
from .reward import EXTRA_PRESETS, REWARD_PRESETS, RewardConfig

ANCHOR = "balanced"          # stored return used to recover the dropped-demand sum D
COUNT_COLUMNS = ("server_steps", "sla_steps", "over_steps", "scaling_actions", "futile_requests")
RESCORE_TOL = 1e-9


def _check_columns(episodes: pd.DataFrame) -> None:
    missing = [c for c in COUNT_COLUMNS + (f"return_{ANCHOR}",) if c not in episodes]
    if missing:
        raise ValueError(f"episodes lack the columns needed to rescore: {missing}")


def drop_sum(episodes: pd.DataFrame, n_max: int) -> pd.Series:
    """D = sum_t dropped_t / D_max per episode, recovered from the stored balanced return."""
    _check_columns(episodes)
    w = REWARD_PRESETS[ANCHOR]
    rest = (w.w_cost * episodes.server_steps / n_max + w.w_sla * episodes.sla_steps + w.w_over * episodes.over_steps
            + w.w_chg * (episodes.scaling_actions + episodes.futile_requests))
    return (-episodes[f"return_{ANCHOR}"] - rest) / w.w_drop


def rescore(episodes: pd.DataFrame, w: RewardConfig, n_max: int) -> pd.Series:
    """Episode return under the weights ``w`` (exact up to floating-point rounding; see module docstring)."""
    d = drop_sum(episodes, n_max)
    return -(w.w_cost * episodes.server_steps / n_max + w.w_sla * episodes.sla_steps + w.w_over * episodes.over_steps
             + w.w_chg * (episodes.scaling_actions + episodes.futile_requests) + w.w_drop * d)


def add_returns(episodes: pd.DataFrame, presets: Mapping[str, RewardConfig], n_max: int) -> pd.DataFrame:
    """Copy of ``episodes`` with a ``return_<name>`` column for every preset that does not have one yet."""
    out = episodes.copy()
    for name, w in presets.items():
        if f"return_{name}" not in out:
            out[f"return_{name}"] = rescore(out, w, n_max)
    return out


def rescore_check(episodes: pd.DataFrame, n_max: int, extra_presets: Mapping[str, RewardConfig] = EXTRA_PRESETS
                  ) -> pd.DataFrame:
    """Rescored vs stored returns. One row per check with the number of episodes and max |difference|:

    * every study preset other than the anchor, on every episode (agents and baselines);
    * for agent episodes trained under an extra preset: ``return_env`` (the training reward, summed by the
      env itself) vs the rescored return under that preset."""
    rows = []
    for name, w in REWARD_PRESETS.items():
        if name == ANCHOR or f"return_{name}" not in episodes:
            continue
        d = (rescore(episodes, w, n_max) - episodes[f"return_{name}"]).abs()
        rows.append({"check": f"return_{name} (stored) vs rescored", "episodes": len(d), "max_abs_diff": float(d.max())})
    if "preset" in episodes:
        for name, w in extra_presets.items():
            ep = episodes[episodes.preset == name]
            if len(ep):
                d = (rescore(ep, w, n_max) - ep["return_env"]).abs()
                rows.append({"check": f"return_env of agents trained under {name} vs rescored", "episodes": len(d),
                             "max_abs_diff": float(d.max())})
    out = pd.DataFrame(rows)
    out["ok"] = out.max_abs_diff < RESCORE_TOL
    return out


def paired_metrics(episodes: pd.DataFrame, a: str, b: str, metrics: Sequence[str],
                   scenarios: Sequence[str] | None = None) -> pd.DataFrame:
    """a - b on identical test traces for several metrics (each side averaged over its training seeds;
    95 % t-interval over traces; wins = traces where a is strictly larger)."""
    ep = episodes[episodes.policy.isin([a, b])]
    if scenarios is not None:
        ep = ep[ep.scenario.isin(scenarios)]
    rows = []
    for m in metrics:
        pt = per_trace(ep, m)
        rows.append({"a": a, "b": b, "metric": m, **paired_difference(pt[a], pt[b])})
    return pd.DataFrame(rows)


def same_setup_except_presets(cfg, extras_cfg) -> list[str]:
    """Config sections in which ``extras_cfg`` differs from ``cfg``, apart from added reward presets.
    Empty list = the extras are trained and tested exactly like the registry experiments."""
    a, b = cfg.to_dict(), extras_cfg.to_dict()
    diff = [k for k in a if k != "reward" and a[k] != b.get(k)]
    ra, rb = a["reward"], b["reward"]
    if ra["default_preset"] != rb["default_preset"] or any(rb["presets"].get(k) != v for k, v in ra["presets"].items()):
        diff.append("reward")
    return diff


__all__ = ["ANCHOR", "COUNT_COLUMNS", "RESCORE_TOL", "drop_sum", "rescore", "add_returns", "rescore_check",
           "paired_metrics", "same_setup_except_presets"]
