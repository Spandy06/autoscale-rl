"""Reward-design study (Module 9 of autoscale_rl; proposal RQ4).

The same two agents (Q-Learning, DQN) are trained under each reward preset with everything else fixed
(one-factor design: only lambda = w_sla = w_drop changes, 0.25 / 1 / 4). Training and evaluation use
the Module 8 runner (``autoscale_rl.experiments``); this module only *reads* its results and computes

* which registry experiments form the study and that they differ in the preset only;
* the cross-scoring table: every test rollout re-scored under every preset (``return_<preset>``);
* the diagonal check: under each scoring preset B, is the agent trained under B the best of the three
  trainings of that agent (paired by test trace)?

Scores under different presets are on different scales, so comparisons are made *within a column*
(same scoring preset), never along a row.

Light import (numpy, pandas only). Original implementation.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .experiments import AGENTS, ResolvedSpec, paired_difference, per_trace
from .reward import EXTRA_PRESETS, REWARD_PRESETS


def preset_order(cfg) -> list[str]:
    """Presets of ``cfg.reward.presets`` sorted by the SLA weight (cost_focused, balanced, sla_focused)."""
    return sorted(cfg.reward.presets, key=lambda k: (cfg.reward.presets[k].w_sla, k))


def check_preset_consistency(cfg) -> None:
    """The env trains on ``cfg.reward.presets`` (YAML) while the evaluation harness scores every rollout
    under the code presets ``reward.REWARD_PRESETS`` (the ``return_<preset>`` columns). The cross-scoring
    table is only meaningful if both are the same weights; raise otherwise.

    Module 12: a YAML may also carry the extra presets of ``reward.EXTRA_PRESETS`` (configs/extras.yaml);
    each must equal its code definition, because returns under them are derived from the code weights
    (``extras.rescore``). For configs/default.yaml (no extras) the check is exactly the Module 9 one."""
    yaml_p = {k: v.to_dict() for k, v in cfg.reward.presets.items()}
    code_p = {k: v.to_dict() for k, v in REWARD_PRESETS.items()}
    extra_p = {k: v.to_dict() for k, v in EXTRA_PRESETS.items()}
    expected = {**code_p, **{k: extra_p[k] for k in yaml_p if k in extra_p}}
    if yaml_p != expected:
        diff = sorted(k for k in set(yaml_p) | set(expected) if yaml_p.get(k) != expected.get(k))
        raise ValueError(
            "reward.presets in the YAML differ from reward.REWARD_PRESETS (or reward.EXTRA_PRESETS) for "
            f"{diff}; return_<preset> columns would not match the training reward. Edit both together.")


def study_specs(specs: Mapping[str, object], cfg) -> dict[tuple[str, str], ResolvedSpec]:
    """{(agent, preset): resolved spec} for every registry entry trained on all scenarios.

    Raises if an (agent, preset) pair has two such entries, or if the trainings of one agent differ in
    anything other than the preset (seeds, episodes) — that would break the one-factor design."""
    out: dict[tuple[str, str], ResolvedSpec] = {}
    for s in specs.values():
        r = s.resolve(cfg)
        if r.exclude_scenarios:
            continue
        key = (r.agent, r.preset)
        if key in out:
            raise ValueError(f"two in-distribution experiments for {key}: {out[key].id}, {r.id}")
        out[key] = r
    for agent in AGENTS:
        rs = [r for (a, _), r in out.items() if a == agent]
        if len({(r.seeds, r.episodes) for r in rs}) > 1:
            raise ValueError(f"{agent}: the reward-study experiments differ in seeds or episodes "
                             f"({[(r.id, r.seeds, r.episodes) for r in rs]}); only the preset may change")
    return out


def complete_agents(study: Mapping[tuple[str, str], ResolvedSpec], presets: Sequence[str]) -> list[str]:
    """Agents trained under every preset (the ones the study can report on)."""
    return [a for a in AGENTS if all((a, p) in study for p in presets)]


def return_env_gap(episodes: pd.DataFrame) -> float:
    """max |return_env - return_<training preset>| over agent episodes (should be ~0)."""
    gaps = [(g["return_env"] - g[f"return_{p}"]).abs().max() for p, g in episodes.groupby("preset")]
    return float(max(gaps)) if gaps else float("nan")


def cross_scores(episodes: pd.DataFrame, study: Mapping[tuple[str, str], ResolvedSpec],
                 presets: Sequence[str], scenarios: Sequence[str] | None = None) -> pd.DataFrame:
    """Rows (agent, trained): mean and std over training seeds of the per-seed mean ``return_<scored>``
    over the test traces (optionally of some scenarios only). Columns ``<scored>_mean``, ``<scored>_std``."""
    rows = []
    for (agent, trained), r in study.items():
        ep = episodes[episodes.policy == r.id]
        if scenarios is not None:
            ep = ep[ep.scenario.isin(scenarios)]
        per_seed = ep.groupby("train_seed")[[f"return_{p}" for p in presets]].mean()
        row = {"agent": agent, "trained": trained, "experiment": r.id, "n_seeds": len(per_seed)}
        for p in presets:
            row[f"{p}_mean"] = float(per_seed[f"return_{p}"].mean())
            row[f"{p}_std"] = float(per_seed[f"return_{p}"].std(ddof=1)) if len(per_seed) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def diagonal_check(episodes: pd.DataFrame, study: Mapping[tuple[str, str], ResolvedSpec],
                   presets: Sequence[str], agents: Sequence[str] | None = None) -> pd.DataFrame:
    """For each agent and scoring preset B: the agent trained under B minus the agent trained under each
    other preset A, paired by test trace on ``return_B`` (each side averaged over its training seeds).

    ``verdict`` per (agent, B): ``best`` if the own-preset training has the highest mean return under B;
    ``tie`` if another training is higher but the paired 95 % interval of (own - other) includes 0;
    ``exception`` if another training is significantly better."""
    agents = list(agents) if agents is not None else complete_agents(study, presets)
    rows = []
    for agent in agents:
        for b in presets:
            own = study[(agent, b)].id
            pt = per_trace(episodes[episodes.agent == agent], f"return_{b}")
            diffs = []
            for a in presets:
                if a == b:
                    continue
                d = paired_difference(pt[own], pt[study[(agent, a)].id])
                diffs.append(d)
                rows.append({"agent": agent, "scored": b, "own": own, "other_trained": a, **d})
            worst = min(diffs, key=lambda d: d["mean"])
            verdict = "best" if worst["mean"] >= 0 else ("tie" if worst["hi"] >= 0 else "exception")
            for r in rows[-len(diffs):]:
                r["verdict"] = verdict
    return pd.DataFrame(rows)


def best_policy_per_preset(summary: pd.DataFrame, presets: Sequence[str], scenario: str = "all") -> dict:
    """{preset: (policy, mean return)} — the highest mean ``return_<preset>`` among the rows of a
    ``summarize``/``summarize_over_seeds`` table for one scenario."""
    s = summary[summary.scenario == scenario]
    out = {}
    for p in presets:
        i = s[f"return_{p}_mean"].idxmax()
        out[p] = (s.loc[i, "policy"], float(s.loc[i, f"return_{p}_mean"]))
    return out


def exchange_rate_table(cfg) -> pd.DataFrame:
    """Preset weights and the SLA exchange rate (server-steps one SLA-violation step is worth)."""
    from .reward import sla_exchange_rate
    rows = []
    for p in preset_order(cfg):
        w = cfg.reward.presets[p]
        rows.append({"preset": p, **w.to_dict(), "server_steps_per_sla_step": sla_exchange_rate(w, cfg.cluster)})
    return pd.DataFrame(rows)


def reference_allocations(cfg, scenarios: Sequence[str] | None = None, seeds: Sequence[int] | None = None,
                          presets: Mapping | None = None) -> pd.DataFrame:
    """Hand-made allocations scored under every preset on the given traces (default: the test traces).

    * ``oracle``: clairvoyant n_t = required(d_t), any jump size — zero SLA violations, least cost that
      achieves it (the Module 3 calibration reference; not a feasible policy);
    * ``lag1``: required(d_{t-1}) — just enough, one step late;
    * ``static_min``: ``cluster.min_servers`` all day — the cheapest possible cluster.

    One row per (allocation, scenario, workload_seed) with SLA %, dropped %, mean servers and
    ``return_<preset>``. The first step counts as 'hold'; later steps as the implied up/down/hold."""
    from .reward import compute_reward
    from .simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, required_servers, simulate_step
    from .workloads import generate_workload

    presets = REWARD_PRESETS if presets is None else presets
    scenarios = list(cfg.evaluation.scenarios if scenarios is None else scenarios)
    seeds = list(cfg.evaluation.seeds if seeds is None else seeds)
    cl = cfg.cluster
    rows = []
    for sc in scenarios:
        for k in seeds:
            d = generate_workload(sc, seed=int(k), cluster=cl, workload=cfg.workload)
            req = [required_servers(x, cl) for x in d]
            allocs = {"oracle": req, "lag1": [req[0]] + req[:-1], "static_min": [cl.min_servers] * len(d)}
            for name, n in allocs.items():
                ret = {p: 0.0 for p in presets}
                sla = dropped = 0.0
                for t, x in enumerate(d):
                    o = simulate_step(n[t], x, cl, cfg.simulator)
                    a = ACTION_HOLD if t == 0 or n[t] == n[t - 1] else (ACTION_UP if n[t] > n[t - 1] else ACTION_DOWN)
                    sla += float(o.sla_violation)
                    dropped += o.dropped
                    for p, w in presets.items():
                        ret[p] += compute_reward(o, a, w)[0]
                rows.append({"policy": name, "scenario": sc, "workload_seed": int(k), "sla_pct": 100.0 * sla / len(d),
                             "dropped_pct": 100.0 * dropped / max(float(d.sum()), 1e-12),
                             "mean_servers": float(sum(n)) / len(n), **{f"return_{p}": v for p, v in ret.items()}})
    return pd.DataFrame(rows)


__all__ = ["reference_allocations","preset_order", "check_preset_consistency", "study_specs", "complete_agents", "return_env_gap",
           "cross_scores", "diagonal_check", "best_policy_per_preset", "exchange_rate_table"]
