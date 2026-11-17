"""Evaluation harness and metrics (Module 5 of autoscale_rl).

Every policy (baseline or learned agent) is run by the same code on the same evaluation traces
(recommendation R1): ``env.reset(options={"scenario": s, "workload_seed": k})`` with k from
``workloads.eval_seeds`` (>= 2**30, never used in training), then the policy acts until the
episode is truncated after T = 288 decisions. All metrics are computed from the per-step
``info`` the env returns (simulator outcome + reward breakdown), so nothing is re-simulated.

Per-episode metrics (requirement E9)
------------------------------------
cumulative reward   return_env (preset the env was built with) and return_<preset> for every
                    reward preset, recomputed from the logged outcomes (dynamics do not depend on
                    the preset, so one rollout gives all three)
resource usage      mean_servers, server_steps (sum of n over the episode)
estimated cost      cost (sum of n * price_per_server_step)
CPU utilisation     mean_cpu_util, p95_cpu_util; CPU is capped at 100 % (served / capacity),
                    overload shows up as SLA violation and dropped demand instead
SLA violations      sla_steps, sla_pct (util > sla_util)
scaling actions     scaling_actions = scale_ups + scale_downs (actual changes in n);
                    futile_requests (requested change that the bounds clipped)
oscillation         reversals: actual changes that undo the previous step's actual change
                    (+1 then -1, or -1 then +1, on consecutive steps); reversal_pct = 100 *
                    reversals / scaling_actions (0 if no change). Added in Module 7.
over-provisioning   over_steps, over_pct (util < over_util with n > min); mean_excess_servers
under-provisioning  under_steps, under_pct (demand dropped); mean_shortfall_servers; dropped_pct
allocation gap      mean_excess_servers = mean(max(0, n - req)), mean_shortfall_servers =
                    mean(max(0, req - n)), req = required_servers(d) (fewest servers with util <= sla)

The reset step (n_0 serving d_0) is not a decision and is excluded, as in Module 4.

Original implementation.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .reward import REWARD_PRESETS, RewardConfig, compute_reward
from .simulator import StepOutcome
from .workloads import SCENARIOS, eval_seeds

OUTCOME_COLUMNS = ("servers", "demand", "capacity", "cpu_util", "served", "dropped", "sla_violation",
                   "over_provisioned", "under_provisioned", "cost", "required_servers",
                   "server_fraction", "dropped_fraction")
TERM_COLUMNS = ("cost", "sla", "over", "change", "drop")

# Metrics reported in summaries (order = column order).
METRICS = (
    "return_env", "mean_servers", "server_steps", "cost", "mean_cpu_util", "p95_cpu_util",
    "sla_steps", "sla_pct", "scale_ups", "scale_downs", "scaling_actions", "futile_requests",
    "reversals", "reversal_pct",
    "over_steps", "over_pct", "under_steps", "under_pct", "dropped_pct",
    "mean_excess_servers", "mean_shortfall_servers",
)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class EvaluationConfig:
    """``evaluation:`` section of configs/default.yaml.

    n_seeds: evaluation seeds per scenario, ``eval_seeds(n_seeds)`` (all >= 2**30).
    scenarios: scenarios to evaluate on.
    """

    n_seeds: int = 10
    scenarios: tuple[str, ...] = SCENARIOS

    def __post_init__(self) -> None:
        n = self.n_seeds
        if isinstance(n, bool) or not isinstance(n, (numbers.Integral, np.integer)) or n < 1:
            raise ValueError(f"n_seeds must be a positive int, got {n!r}")
        sc = tuple(self.scenarios)
        if not sc:
            raise ValueError("scenarios must not be empty")
        bad = set(sc) - set(SCENARIOS)
        if bad:
            raise ValueError(f"unknown scenarios: {sorted(bad)}")
        if len(set(sc)) != len(sc):
            raise ValueError("scenarios must not repeat")
        object.__setattr__(self, "n_seeds", int(n))
        object.__setattr__(self, "scenarios", sc)

    @property
    def seeds(self) -> list[int]:
        return eval_seeds(self.n_seeds)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "EvaluationConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown evaluation keys: {sorted(unknown)}")
        if "scenarios" in data:
            data["scenarios"] = tuple(data["scenarios"] or ())
        return cls(**data)

    def to_dict(self) -> dict:
        return {"n_seeds": self.n_seeds, "scenarios": list(self.scenarios)}


# --------------------------------------------------------------------------- rollouts
def rollout(policy, env, scenario: str, workload_seed: int | None = None, *, initial_servers: Any = None,
            demand: Sequence[float] | None = None) -> pd.DataFrame:
    """Run one evaluation episode; return the per-step trace (one row per decision, T rows).

    Columns: t (1..T, the step whose demand is served), hour, scenario, workload_seed, action,
    action_name, prev_servers, scaled, reward, the StepOutcome fields, and r_<term> for each
    reward term. ``initial_servers`` overrides ``policy.start_servers(scenario)``.
    ``demand`` replaces the generated trace by a caller-supplied one (``scenario`` is then only a
    label; ``workload_seed`` is ignored) — used for hand-checked tests and, later, real traces.
    """
    start = initial_servers
    if start is None and hasattr(policy, "start_servers"):
        start = policy.start_servers(scenario)
    if demand is not None:
        options: dict[str, Any] = {"demand": demand, "scenario": scenario}
    elif workload_seed is None:
        raise ValueError("workload_seed is required unless a demand trace is given")
    else:
        options = {"scenario": scenario, "workload_seed": int(workload_seed)}
    if start is not None:
        options["initial_servers"] = start
    obs, info = env.reset(options=options)
    if hasattr(policy, "reset"):
        policy.reset(info)
    rows = []
    done = False
    while not done:
        action = policy.act(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        row = {"t": info["t"], "scenario": info["scenario"], "workload_seed": info["workload_seed"],
               "action": info["action"], "action_name": info["action_name"],
               "prev_servers": info["prev_servers"], "scaled": bool(info["scaled"]), "reward": float(reward)}
        row.update(info["outcome"])
        row.update({f"r_{k}": info["reward_terms"][k] for k in TERM_COLUMNS})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(1, "hour", df["t"] * env.workload.step_minutes / 60.0)
    return df


def preset_returns(trace: pd.DataFrame, presets: Mapping[str, RewardConfig]) -> dict[str, float]:
    """Episode return under each preset, recomputed from the logged outcomes and actions."""
    outcomes = [StepOutcome(**r) for r in trace[list(OUTCOME_COLUMNS)].to_dict("records")]
    actions = trace["action"].tolist()
    return {name: float(sum(compute_reward(o, a, cfg)[0] for o, a in zip(outcomes, actions)))
            for name, cfg in presets.items()}


def episode_metrics(trace: pd.DataFrame, presets: Mapping[str, RewardConfig] | None = None) -> dict[str, float]:
    """All E9 metrics for one episode trace (see module docstring)."""
    presets = REWARD_PRESETS if presets is None else presets
    n_steps = len(trace)
    if n_steps == 0:
        raise ValueError("empty trace")
    n = trace["servers"].to_numpy(float)
    req = trace["required_servers"].to_numpy(float)
    cpu = np.minimum(trace["cpu_util"].to_numpy(float), 1.0)
    delta = trace["servers"].to_numpy(int) - trace["prev_servers"].to_numpy(int)
    requested = trace["action"].to_numpy(int) != 1
    total_demand = float(trace["demand"].sum())
    m = {
        "n_steps": n_steps,
        "return_env": float(trace["reward"].sum()),
        "mean_servers": float(n.mean()),
        "server_steps": float(n.sum()),
        "cost": float(trace["cost"].sum()),
        "mean_cpu_util": float(cpu.mean()),
        "p95_cpu_util": float(np.quantile(cpu, 0.95)),
        "sla_steps": int(trace["sla_violation"].sum()),
        "scale_ups": int((delta > 0).sum()),
        "scale_downs": int((delta < 0).sum()),
        "futile_requests": int((requested & ~trace["scaled"].to_numpy(bool)).sum()),
        "reversals": int((delta[1:] * delta[:-1] < 0).sum()),
        "over_steps": int(trace["over_provisioned"].sum()),
        "under_steps": int(trace["under_provisioned"].sum()),
        "dropped_pct": 100.0 * float(trace["dropped"].sum()) / total_demand if total_demand > 0 else 0.0,
        "mean_excess_servers": float(np.maximum(n - req, 0).mean()),
        "mean_shortfall_servers": float(np.maximum(req - n, 0).mean()),
    }
    m["scaling_actions"] = m["scale_ups"] + m["scale_downs"]
    m["reversal_pct"] = 100.0 * m["reversals"] / m["scaling_actions"] if m["scaling_actions"] else 0.0
    m["sla_pct"] = 100.0 * m["sla_steps"] / n_steps
    m["over_pct"] = 100.0 * m["over_steps"] / n_steps
    m["under_pct"] = 100.0 * m["under_steps"] / n_steps
    for name, ret in preset_returns(trace, presets).items():
        m[f"return_{name}"] = ret
    return m


@dataclass
class EvaluationResult:
    """``episodes``: one row per (policy, scenario, workload_seed). ``traces``: per-step frames for
    the episodes that were asked to be kept, keyed by (policy, scenario, workload_seed)."""

    episodes: pd.DataFrame
    traces: dict[tuple[str, str, int], pd.DataFrame] = field(default_factory=dict)


def evaluate(
    policy,
    env,
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    *,
    presets: Mapping[str, RewardConfig] | None = None,
    policy_name: str | None = None,
    keep_traces: bool | Iterable[tuple[str, int]] = False,
    trace_dir: str | Path | None = None,
) -> EvaluationResult:
    """Evaluate ``policy`` on every (scenario, seed); default: all scenarios x ``eval_seeds(10)``.

    keep_traces: True keeps every per-step trace; an iterable of (scenario, seed) keeps those.
    trace_dir: if given, kept traces are also written as CSV ``<policy>__<scenario>__<seed>.csv``.
    """
    scenarios = tuple(SCENARIOS if scenarios is None else scenarios)
    seeds = tuple(eval_seeds(10) if seeds is None else seeds)
    presets = REWARD_PRESETS if presets is None else presets
    name = policy_name or getattr(policy, "name", type(policy).__name__)
    keep = None if keep_traces is True else set() if keep_traces is False else {(s, int(k)) for s, k in keep_traces}
    rows, traces = [], {}
    for sc in scenarios:
        for k in seeds:
            trace = rollout(policy, env, sc, int(k))
            rows.append({"policy": name, "scenario": sc, "workload_seed": int(k), **episode_metrics(trace, presets)})
            if keep is None or (sc, int(k)) in keep:
                traces[(name, sc, int(k))] = trace
    if trace_dir is not None and traces:
        out = Path(trace_dir)
        out.mkdir(parents=True, exist_ok=True)
        for (p, sc, k), tr in traces.items():
            tr.to_csv(out / f"{p}__{sc}__{k}.csv", index=False)
    return EvaluationResult(pd.DataFrame(rows), traces)


def evaluate_many(policies: Mapping[str, Any], env, scenarios=None, seeds=None, **kw) -> EvaluationResult:
    """``evaluate`` for several policies on identical traces; episodes concatenated."""
    frames, traces = [], {}
    for name, pol in policies.items():
        res = evaluate(pol, env, scenarios, seeds, policy_name=name, **kw)
        frames.append(res.episodes)
        traces.update(res.traces)
    return EvaluationResult(pd.concat(frames, ignore_index=True), traces)


def summarize(
    episodes: pd.DataFrame,
    metrics: Sequence[str] | None = None,
    by: Sequence[str] = ("policy", "scenario"),
    *,
    overall: bool = True,
) -> pd.DataFrame:
    """Mean, std and episode count per group; columns ``<metric>_mean`` / ``<metric>_std``.

    overall=True adds rows with scenario == "all" (every episode of the policy pooled).
    std is the sample std over evaluation episodes (traces), not over training seeds.
    """
    if metrics is None:
        metrics = [m for m in METRICS if m in episodes] + sorted(
            c for c in episodes if c.startswith("return_") and c != "return_env")
    metrics = list(metrics)
    frames = [episodes]
    if overall and "scenario" in by:
        frames.append(episodes.assign(scenario="all"))
    data = pd.concat(frames, ignore_index=True)
    g = data.groupby(list(by), sort=False)[metrics]
    mean, std = g.mean(), g.std(ddof=1)
    out = pd.concat({"mean": mean, "std": std}, axis=1)
    out.columns = [f"{m}_{stat}" for stat, m in out.columns]
    out = out[[f"{m}_{s}" for m in metrics for s in ("mean", "std")]]
    out.insert(0, "episodes", g.size())
    return out.reset_index()
