"""Consolidated results for the final report (Module 10 of autoscale_rl).

Reads what the earlier modules wrote (``results/experiments/`` from the Module 8 runner, the Module 5-9
tables) and builds the report's tables, a consistency check against the module tables, and a check of
the numbers quoted in the feature reports. Nothing is trained and no agent is loaded: every agent
number comes from the saved test episodes, every baseline number from ``_baselines/episodes.csv``.

* ``load_episodes``       agent test episodes of the finished registry experiments + baseline episodes
* ``summary_table``       one row per (policy, scenario): agents over training seeds, baselines over traces
* ``paired_rows``         paired differences on identical test traces (pooled and per scenario)
* ``per_seed_table``      every (experiment, training seed), pooled over the test traces
* ``compare_frames``      max |new - old| over the shared cells of two tables (consistency check)
* ``load_claims`` / ``check_claims``   numbers quoted in the reports, re-derived and compared at the
  printed precision (``configs/report_claims.yaml``)

Every reported number is on the test seeds (2**30 + i). Light import (numpy, pandas, yaml).
Original implementation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .evaluation import summarize
from .experiments import BASELINE_DIR, paired_difference, per_trace, summarize_over_seeds

DEFAULT_CLAIMS = Path(__file__).resolve().parent.parent / "configs" / "report_claims.yaml"

# Policies of the consolidated table, in report order: (policy id, label, trained under / note).
AGENT_ROWS = [(f"{a}_{p}", lab, p) for a, lab in (("q_learning", "Q-Learning"), ("dqn", "DQN"))
              for p in ("cost_focused", "balanced", "sla_focused")]
BASELINE_ROWS = [("threshold", "CPU threshold (0.75 / 0.35)", "—"),
                 ("static_p95", "static p95, per scenario (knows the label)", "—"),
                 ("static_p95_pooled", "static p95, one size for all scenarios", "—"),
                 ("static_max", "static max (20 servers)", "—"),
                 ("random", "random", "—")]
REPORT_METRICS = ("return_env", "return_cost_focused", "return_balanced", "return_sla_focused", "sla_pct",
                  "dropped_pct", "mean_servers", "cost", "mean_cpu_util", "scaling_actions", "reversal_pct",
                  "over_pct", "under_pct", "mean_excess_servers", "mean_shortfall_servers")


# --------------------------------------------------------------------------- formatting
def fmt(mean: float, std: float | None = None, d: int = 2) -> str:
    """'m ± s' (s omitted when missing / NaN). Minus signs stay ASCII so tables diff cleanly."""
    if std is None or not np.isfinite(std):
        return f"{mean:.{d}f}"
    return f"{mean:.{d}f} ± {std:.{d}f}"


def md_table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- loading
def finished_experiments(root: str | Path, ids: Sequence[str]) -> list[str]:
    """Registry ids (in registry order) whose experiment-level results exist under ``root``."""
    return [i for i in ids if (Path(root) / i / "summary.csv").exists()]


def load_episodes(root: str | Path, ids: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(agent episodes of the given finished experiments, baseline episodes). Agent rows carry
    ``train_seed``; baseline rows do not (deterministic policies)."""
    root = Path(root)
    frames = []
    for i in ids:
        ep = pd.read_csv(root / i / "episodes.csv", keep_default_na=False, na_values=[""])
        ep["exclude"] = ep["exclude"].fillna("").astype(str)
        frames.append(ep)
    agent_ep = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    base_ep = pd.read_csv(root / BASELINE_DIR / "episodes.csv")
    return agent_ep, base_ep


def summary_table(agent_ep: pd.DataFrame, base_ep: pd.DataFrame,
                  metrics: Sequence[str] = REPORT_METRICS) -> pd.DataFrame:
    """Per (policy, scenario incl. 'all'): agents = mean/std over training seeds of the per-seed mean over
    traces (R5, the Module 6-9 protocol); baselines = mean/std over traces (Module 5 protocol)."""
    parts = []
    if len(agent_ep):
        parts.append(summarize_over_seeds(agent_ep, [m for m in metrics if m in agent_ep]))
    parts.append(summarize(base_ep, metrics=[m for m in metrics if m in base_ep]))
    return pd.concat(parts, ignore_index=True)


def all_episodes(agent_ep: pd.DataFrame, base_ep: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([agent_ep, base_ep], ignore_index=True)


def paired_rows(episodes: pd.DataFrame, comparisons: Sequence[tuple[str, str]], metric: str,
                scenarios: Sequence[str]) -> pd.DataFrame:
    """For each (a, b): a - b on identical test traces (agents averaged over their training seeds),
    pooled over ``scenarios`` (mean, median, 95 % t-interval, strict wins/losses) plus the mean paired
    difference within each scenario (``mean_<scenario>``)."""
    ep = episodes[episodes.scenario.isin(scenarios)]
    pt = per_trace(ep, metric)
    rows = []
    for a, b in comparisons:
        d = paired_difference(pt[a], pt[b])
        per_sc = {f"mean_{sc}": float((pt.loc[sc, a] - pt.loc[sc, b]).mean()) for sc in scenarios}
        rows.append({"a": a, "b": b, "metric": metric, **d, **per_sc})
    return pd.DataFrame(rows)


def per_seed_table(agent_ep: pd.DataFrame, root: str | Path | None = None) -> pd.DataFrame:
    """One row per (experiment, training seed), pooled over all test traces it was tested on:
    return under its training preset, SLA %, dropped %, mean servers, scaling actions, undone %; plus
    training time from ``done.json`` when ``root`` is given."""
    rows = []
    for (exp, seed), g in agent_ep.groupby(["policy", "train_seed"], sort=False):
        preset = g["preset"].iloc[0]
        row = {"experiment": exp, "agent": g["agent"].iloc[0], "preset": preset, "exclude": g["exclude"].iloc[0],
               "train_seed": int(seed), "episodes": len(g), "return_own": g[f"return_{preset}"].mean(),
               **{m: g[m].mean() for m in ("return_balanced", "sla_pct", "dropped_pct", "mean_servers",
                                           "scaling_actions", "reversal_pct")}}
        if root is not None:
            f = Path(root) / exp / f"seed{int(seed)}" / "done.json"
            row["train_seconds"] = json.loads(f.read_text()).get("train_seconds", np.nan) if f.exists() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- consistency
def compare_frames(new: pd.DataFrame, old: pd.DataFrame, keys: Sequence[str],
                   columns: Sequence[str] | None = None) -> dict:
    """Max |new - old| over the numeric cells both tables share (rows matched on ``keys``; columns: the
    given ones, else every shared ``*_mean`` / ``*_std`` column). Cells empty (NaN) in ``old`` were not
    computed by the earlier module and are skipped; a value missing in ``new`` but present in ``old`` counts
    as a difference (``inf``). Returns rows, cols, cells compared, max_abs_diff, missing_rows (of ``old``)."""
    keys = list(keys)
    a, b = new.set_index(keys), old.set_index(keys)
    rows = a.index.intersection(b.index)
    if columns is None:
        columns = [c for c in a.columns if c in b.columns and c.endswith(("_mean", "_std"))]
    cols = [c for c in columns if c in a.columns and c in b.columns]
    out = {"rows": len(rows), "cols": len(cols), "cells": 0, "max_abs_diff": float("nan"),
           "missing_rows": len(b.index.difference(a.index))}
    if len(rows) == 0 or not cols:
        return out
    x = a.loc[rows, cols].to_numpy(dtype=float)
    y = b.loc[rows, cols].to_numpy(dtype=float)
    present = ~np.isnan(y)
    out["cells"] = int(present.sum())
    if not present.any():
        return out
    if np.isnan(x[present]).any():
        out["max_abs_diff"] = float("inf")
        return out
    out["max_abs_diff"] = float(np.max(np.abs(x[present] - y[present])))
    return out


def verdict(max_abs_diff: float) -> str:
    if not np.isfinite(max_abs_diff):
        return "DIFFERENT" if max_abs_diff == float("inf") else "not compared"
    return "identical" if max_abs_diff < 1e-9 else ("rounding only" if max_abs_diff < 1e-6 else "DIFFERENT")


# --------------------------------------------------------------------------- quoted numbers
def load_claims(path: str | Path = DEFAULT_CLAIMS) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text())
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list):
        raise ValueError(f"{path}: expected a mapping with a 'claims:' list")
    seen = set()
    for c in claims:
        for k in ("id", "source", "quoted"):
            if k not in c:
                raise ValueError(f"claim {c!r}: missing {k!r}")
        if c["id"] in seen:
            raise ValueError(f"duplicate claim id {c['id']!r}")
        seen.add(c["id"])
        kinds = [k for k in ("summary", "paired", "reference") if k in c]
        if len(kinds) != 1:
            raise ValueError(f"claim {c['id']}: exactly one of summary / paired / reference required")
        c["quoted"] = str(c["quoted"]).replace("−", "-").replace("+", "")
        float(c["quoted"])
    return claims


def decimals(quoted: str) -> int:
    return len(quoted.split(".")[1]) if "." in quoted else 0


def claim_value(claim: Mapping, summary: pd.DataFrame, episodes: pd.DataFrame,
                reference: pd.DataFrame | None = None) -> float:
    """The number a claim quotes, recomputed from the results.

    summary:   {policy, metric, scenario='all', stat='mean'}       -> summary_table cell
    paired:    {a, b, metric, scenario='all', stat='mean'}         -> paired_difference on test traces
               (stat: mean | median | lo | hi | wins | losses; scenario 'all' = the 5 scenarios pooled)
    reference: {policy, metric}                                    -> mean over the test traces"""
    if "summary" in claim:
        q = claim["summary"]
        s = summary.set_index(["policy", "scenario"])
        return float(s.loc[(q["policy"], q.get("scenario", "all")), f"{q['metric']}_{q.get('stat', 'mean')}"])
    if "paired" in claim:
        q = claim["paired"]
        sc = q.get("scenario", "all")
        ep = episodes if sc == "all" else episodes[episodes.scenario == sc]
        pt = per_trace(ep[ep.policy.isin([q["a"], q["b"]])], q["metric"])
        return float(paired_difference(pt[q["a"]], pt[q["b"]])[q.get("stat", "mean")])
    q = claim["reference"]
    if reference is None:
        raise ValueError("reference allocations not given")
    g = reference[reference.policy == q["policy"]]
    if "scenario" in q:
        g = g[g.scenario == q["scenario"]]
    return float(g[q["metric"]].mean())


def check_claims(claims: Sequence[Mapping], summary: pd.DataFrame, episodes: pd.DataFrame,
                 reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per claim: quoted text, recomputed value, the value rounded to the quoted precision and a
    status: ``ok`` (equal at the printed precision), ``rounding tie`` (the value lies exactly half-way, so
    either printed digit is a correct rounding), ``MISMATCH`` or ``missing`` (not computable)."""
    rows = []
    for c in claims:
        d = decimals(c["quoted"])
        try:
            v = claim_value(c, summary, episodes, reference)
        except (KeyError, ValueError) as e:
            rows.append({"id": c["id"], "source": c["source"], "quoted": c["quoted"], "value": np.nan,
                         "rounded": "", "status": "missing", "note": f"{type(e).__name__}: {e}"})
            continue
        r = f"{v:.{d}f}"
        if r in ("-0", "-" + "0." + "0" * d):
            r = r[1:]
        q = float(c["quoted"])
        half = 0.5 * 10 ** -d
        if abs(float(r) - q) < half:
            status = "ok"
        elif abs(v - q) <= half * (1 + 1e-6):     # value on the rounding boundary (e.g. -257.15 printed -257.1)
            status = "rounding tie"
        else:
            status = "MISMATCH"
        rows.append({"id": c["id"], "source": c["source"], "quoted": c["quoted"], "value": v, "rounded": r,
                     "status": status, "note": c.get("note", "")})
    return pd.DataFrame(rows)


__all__ = ["AGENT_ROWS", "BASELINE_ROWS", "REPORT_METRICS", "DEFAULT_CLAIMS", "fmt", "md_table",
           "finished_experiments", "load_episodes", "summary_table", "all_episodes", "paired_rows",
           "per_seed_table", "compare_frames", "verdict", "load_claims", "decimals", "claim_value", "check_claims"]
