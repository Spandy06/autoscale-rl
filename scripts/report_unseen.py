"""Module 8: tables and figures for the unseen-workload test (and the runner reproduction check).

Reads results/experiments/ (written by scripts/run_experiments.py). For every registry experiment
with held-out scenarios it finds the in-distribution counterpart (same agent and preset, nothing
held out) and compares both, plus the baselines, on the held-out scenario's test traces.

Outputs (under --out, default results/):
  tables/unseen_tables.md        Tables 8.1-8.5 (Markdown, for the report)
  tables/unseen_summary.csv      every experiment and baseline: mean +- std (agents over training seeds)
  tables/unseen_paired.csv       paired differences used in Table 8.3
  figures/unseen_bars.png        Figure 8.1
  figures/unseen_rollout_<x>.png Figures 8.2 (spike), 8.3 (peak): DQN rollouts on the held-out scenario

Usage:  python scripts/report_unseen.py [--root results/experiments] [--out results]
Original implementation; plot style helpers are imported from scripts/train_q_learning.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_q_learning as tq  # noqa: E402  (fmt, md_table, style, COLORS, INK, MUTED)
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.experiments import (BASELINE_DIR, DEFAULT_REGISTRY, DEFAULT_ROOT, load_registry,  # noqa: E402
                                      load_results, paired_difference, per_trace, summarize_over_seeds)
from autoscale_rl.evaluation import summarize  # noqa: E402

# Palette (validated with the dataviz validator in this plotting order: dqn, q_learning, threshold,
# static; adjacent CVD dE >= 9.2). Held-out variants keep their agent's hue and add hatching.
COLORS = {"dqn": "#008300", "q_learning": "#2a78d6", "threshold": "#eb6834", "static": "#1baf7a"}
LABEL = {"dqn": "DQN", "q_learning": "Q-Learning"}
INK, MUTED = tq.INK, tq.MUTED
METRICS = [("return_balanced", "R balanced", 1), ("sla_pct", "SLA %", 2), ("dropped_pct", "dropped %", 2),
           ("mean_servers", "mean servers", 2), ("scaling_actions", "scaling actions", 1),
           ("reversal_pct", "undone next step %", 0)]
MODULE_CSV = {"q_learning": ("q_learning_summary.csv", "q_learning"), "dqn": ("dqn_summary.csv", "dqn")}


def pairs(specs, cfg):
    """[(held-out spec, in-distribution spec)] for every experiment with a hold-out."""
    res = {k: v.resolve(cfg) for k, v in specs.items()}
    out = []
    for r in res.values():
        if not r.exclude_scenarios:
            continue
        base = [b for b in res.values() if b.agent == r.agent and b.preset == r.preset and not b.exclude_scenarios]
        if not base:
            print(f"warning: no in-distribution experiment for {r.id}; skipped")
            continue
        out.append((r, base[0]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--module-tables", nargs="+", default=None,
                    help="directories with the Module 6/7 summary CSVs to compare with (default: <out>/tables)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    specs = load_registry(a.registry)
    root, out = Path(a.root), Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    prs = pairs(specs, cfg)
    needed = sorted({p.id for pr in prs for p in pr}, key=list(specs).index)
    ins = [k for k, v in specs.items() if not v.exclude_scenarios and k not in needed]
    res = {i: load_results(root, i) for i in needed + [i for i in ins if (root / i / "summary.csv").exists()]}
    base_ep = pd.read_csv(root / BASELINE_DIR / "episodes.csv")
    agent_ep = pd.concat([r["episodes"] for r in res.values()], ignore_index=True)
    summ = pd.concat([summarize_over_seeds(agent_ep), summarize(base_ep, metrics=[m for m, _, _ in METRICS])],
                     ignore_index=True)
    summ.to_csv(out / "tables" / "unseen_summary.csv", index=False)
    S = summ.set_index(["policy", "scenario"])
    md = []

    # ---- Table 8.1: reproduction of Module 6/7 rows
    mts = [Path(p) for p in a.module_tables] if a.module_tables else [out / "tables"]
    rows = []
    for exp_id, r in res.items():
        sp = specs[exp_id].resolve(cfg)
        if sp.exclude_scenarios or sp.preset != cfg.env.reward_preset or sp.agent not in MODULE_CSV:
            continue
        fname, pol = MODULE_CSV[sp.agent]
        for mt in mts:
            f = mt / fname
            if not f.exists():
                rows.append([exp_id, str(f), "not found", "—", "—"])
                continue
            old = pd.read_csv(f)
            old = old[old.policy == pol].set_index("scenario")
            new = r["summary"].set_index("scenario")
            cols = [c for c in old.columns if c in new.columns and c.endswith(("_mean", "_std"))]
            sc = [x for x in new.index if x in old.index]
            mx = float(np.nanmax((new.loc[sc, cols] - old.loc[sc, cols]).abs().to_numpy(dtype=float)))
            rows.append([exp_id, str(f), f"{len(sc)} × {len(cols)}", f"{mx:.2e}",
                         "identical" if mx < 1e-9 else ("rounding only" if mx < 1e-6 else "DIFFERENT")])
    md.append("**Table 8.1 — Runner reproduces the Module 6/7 agents** (summary cells compared: scenario rows × "
              "metric mean/std columns, same training seeds and episodes)\n\n" +
              tq.md_table(["experiment", "Module 6/7 file", "cells", "max abs difference", "verdict"], rows))

    # ---- Table 8.2: held-out scenario, all policies
    paired_rows, t2, t3, t4 = [], [], [], []
    held_scen = sorted({x for h, _ in prs for x in h.exclude_scenarios}, key=list(cfg.evaluation.scenarios).index)
    for sc in held_scen:
        entries = []
        for agent in ("dqn", "q_learning"):
            for h, i in prs:
                if h.agent == agent and sc in h.exclude_scenarios:
                    entries += [(f"{LABEL[agent]} trained on all 5", i.id), (f"{LABEL[agent]} **{sc} unseen**", h.id)]
        entries += [("threshold (no training)", "threshold"),
                    (f"static_p95 pooled without {sc}", f"static_p95_no_{sc}"),
                    ("static_p95 per-scenario (knows label)", "static_p95")]
        for lab, pol in entries:
            r = S.loc[(pol, sc)]
            t2.append([sc, lab] + [tq.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, _, d in METRICS])
    for held, ind in prs:
        x = held.exclude_scenarios
        for sc in x:
            static_no = "static_p95_no_" + "_".join(x)
            # ---- Table 8.3: paired differences on the held-out traces
            ep_sc = pd.concat([agent_ep, base_ep], ignore_index=True)
            ep_sc = ep_sc[ep_sc.scenario == sc]
            for m, lab, d in (("return_balanced", "ΔR", 1), ("sla_pct", "ΔSLA %", 2), ("mean_servers", "Δservers", 2)):
                pt = per_trace(ep_sc, m)
                for other, olab in ((ind.id, "trained on all 5"), ("threshold", "threshold"), (static_no, "static pooled w/o")):
                    pdiff = paired_difference(pt[held.id], pt[other])
                    paired_rows.append({"held_out": sc, "agent": held.agent, "metric": m, "vs": other, **pdiff})
                    if m == "return_balanced" or other == ind.id:
                        better = pdiff["wins"] if m == "return_balanced" else pdiff["losses"]
                        t3.append([sc, LABEL[held.agent], lab, olab, f"{pdiff['mean']:+.{d}f}", f"{pdiff['median']:+.{d}f}",
                                   f"[{pdiff['lo']:+.{d}f}, {pdiff['hi']:+.{d}f}]",
                                   f"{better}/{pdiff['n']}" if m in ("return_balanced", "sla_pct") else "—"])
        # ---- Table 8.4: effect of the hold-out on the seen scenarios
        seen = [s for s in cfg.evaluation.scenarios if s not in held.exclude_scenarios]
        ep2 = agent_ep[agent_ep.scenario.isin(seen) & agent_ep.policy.isin([held.id, ind.id])]
        for m, lab, d in (("return_balanced", "R balanced", 1), ("sla_pct", "SLA %", 2), ("mean_servers", "servers", 2)):
            per_seed = ep2.groupby(["policy", "train_seed"])[m].mean().groupby("policy")
            mm, ss = per_seed.mean(), per_seed.std(ddof=1)
            pdiff = paired_difference(per_trace(ep2, m)[held.id], per_trace(ep2, m)[ind.id])
            t4.append([LABEL[held.agent], ",".join(held.exclude_scenarios), lab, tq.fmt(mm[ind.id], ss[ind.id], d),
                       tq.fmt(mm[held.id], ss[held.id], d), f"{pdiff['mean']:+.{d}f} [{pdiff['lo']:+.{d}f}, "
                       f"{pdiff['hi']:+.{d}f}]"])
    md.append("**Table 8.2 — Unseen-workload test: results on the held-out scenario** (10 test traces; agents: "
              "mean ± std over 3 training seeds, each seed averaged over the traces; baselines: mean ± std over "
              "traces). The held-out agent never saw the scenario in training or validation.\n\n" +
              tq.md_table(["held-out scenario", "policy"] + [lab for _, lab, _ in METRICS], t2))
    md.append("**Table 8.3 — Paired differences on the held-out traces** (held-out agent minus the named policy, "
              "per trace, agent averaged over its 3 seeds; 95 % t-interval over 10 traces; 'better' = traces "
              "where the held-out agent has strictly higher return / strictly fewer SLA steps; ties count as neither)\n\n" +
              tq.md_table(["held-out", "agent", "metric", "vs", "mean diff", "median diff", "95 % CI of mean", "better"], t3))
    md.append("**Table 8.4 — Does removing a scenario from training hurt the scenarios that remain?** (the 4 seen "
              "scenarios pooled, 40 traces; mean ± std over training seeds; paired difference held-out − "
              "all-5 agent, 95 % t-interval over traces)\n\n" +
              tq.md_table(["agent", "held out", "metric", "trained on all 5", "trained without", "difference"], t4))
    # ---- Table 8.5: are the held-out scenario's Q-Learning states new? (tabular agents only)
    t5 = []
    for held, ind in prs:
        if held.agent != "q_learning":
            continue
        for sc in held.exclude_scenarios:
            for spec in (ind, held):
                never, rare = state_coverage(root, spec, sc, cfg)
                t5.append([sc, "trained on all 5" if spec is ind else f"{sc} unseen",
                           f"{np.mean(never):.2f} (max {np.max(never):.2f})", f"{np.mean(rare):.2f} (max {np.max(rare):.2f})"])
    if t5:
        md.append("**Table 8.5 — Q-Learning: share of decisions on the held-out test traces made in states the agent "
                  "never visited (or visited < 10 times) during training** (% of 2,880 decisions per training seed; "
                  "mean over 3 seeds, max in brackets)\n\n" +
                  tq.md_table(["scenario", "Q-Learning", "never visited %", "< 10 visits %"], t5))
    pd.DataFrame(paired_rows).to_csv(out / "tables" / "unseen_paired.csv", index=False)
    (out / "tables" / "unseen_tables.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    if a.no_plots or not prs:
        return

    import matplotlib
    matplotlib.use("Agg")
    fig_bars(S, prs, out / "figures" / "unseen_bars.png")
    held_scen = sorted({s for h, _ in prs for s in h.exclude_scenarios}, key=list(cfg.evaluation.scenarios).index)
    held_scen = sorted(held_scen, key=lambda x: (x != "spike", held_scen.index(x)))   # spike first (Figure 8.2)
    for n, sc in enumerate(held_scen, start=2):
        dq = [(h, i) for h, i in prs if sc in h.exclude_scenarios and h.agent == "dqn"]
        if dq:
            fig_rollout(root, dq[0], sc, cfg, out / "figures" / f"unseen_rollout_{sc}.png", f"Figure 8.{n}")
    print(f"figures -> {out / 'figures'}")


def state_coverage(root, spec, scenario, cfg):
    """Per training seed: % of greedy test decisions on ``scenario`` in states with 0 / < 10 training visits."""
    from autoscale_rl.env import env_from_config
    from autoscale_rl.experiments import load_agent
    env = env_from_config(cfg)
    never, rare = [], []
    for s in spec.seeds:
        ag = load_agent("q_learning", root / spec.id / f"seed{s}" / "agent")
        vis = ag.visits.reshape(ag.n_states, -1).sum(axis=1)
        n0 = n10 = tot = 0
        for k in cfg.evaluation.seeds:
            obs, info = env.reset(options={"scenario": scenario, "workload_seed": int(k)})
            done = False
            while not done:
                v = vis[ag.state(obs)]
                tot, n0, n10 = tot + 1, n0 + (v == 0), n10 + (v < 10)
                obs, _, term, trunc, info = env.step(ag.act(obs, info))
                done = term or trunc
        never.append(100.0 * n0 / tot)
        rare.append(100.0 * n10 / tot)
    return never, rare


BARS_TITLE = ("Figure 8.1 — Unseen-workload test on the 10 held-out test traces (bars: mean; whiskers: std over "
              "training seeds, or over traces for baselines)")


def fig_bars(S, prs, path, fig_title: str | None = BARS_TITLE):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    held_scen = sorted({s for h, _ in prs for s in h.exclude_scenarios}, key=["spike", "peak", "steady", "gradual",
                                                                               "low"].index)
    panels = [("return_balanced", "return (balanced) — higher is better"), ("sla_pct", "SLA-violation steps (%)"),
              ("mean_servers", "mean servers")]
    fig, axes = plt.subplots(len(held_scen), 3, figsize=(15, 4.4 * len(held_scen)), squeeze=False)
    for row, sc in enumerate(held_scen):
        bars = []
        for agent in ("dqn", "q_learning"):
            for h, i in prs:
                if h.agent == agent and sc in h.exclude_scenarios:
                    bars += [(i.id, COLORS[agent], None, f"{LABEL[agent]} trained on all 5"),
                             (h.id, COLORS[agent], "///", f"{LABEL[agent]} {sc} unseen")]
        bars += [("threshold", COLORS["threshold"], None, "threshold"),
                 (f"static_p95_no_{sc}", COLORS["static"], "///", f"static_p95 pooled w/o {sc}")]
        for ax, (m, title) in zip(axes[row], panels):
            for j, (pol, c, hatch, lab) in enumerate(bars):
                r = S.loc[(pol, sc)]
                sd0 = r[f"{m}_std"] if np.isfinite(r[f"{m}_std"]) else 0.0
                # whiskers never below zero on non-negative metrics (Module 10, as in the Module 5 figures)
                lo0 = sd0 if m == "return_balanced" else min(sd0, r[f"{m}_mean"])
                ax.bar(j, r[f"{m}_mean"], 0.78, yerr=[[lo0], [sd0]] if np.isfinite(r[f"{m}_std"]) else None,
                       color="white" if hatch else c, edgecolor=c, hatch=hatch, lw=1.6,
                       error_kw={"lw": 0.8, "ecolor": MUTED, "capsize": 2})
                v = r[f"{m}_mean"]
                sd = r[f"{m}_std"] if np.isfinite(r[f"{m}_std"]) else 0.0
                ax.annotate(f"{v:.1f}" if m != "mean_servers" else f"{v:.2f}", (j, v + sd if v >= 0 else v - sd),
                            ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK,
                            xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
            short = [lab.replace(" trained on all 5", "\nall 5").replace(f" {sc} unseen", f"\n{sc} unseen")
                     .replace(f"static_p95 pooled w/o {sc}", f"static_p95\nw/o {sc}") for _, _, _, lab in bars]
            ax.set_xticks(range(len(bars)), short, fontsize=8)
            ax.margins(y=0.1)
            ax.set_title(f"{sc} (held out) — {title}", loc="left", fontsize=10)
            tq.style(ax)
            ax.axhline(0, color=MUTED, lw=0.8)
        handles = [Patch(facecolor="white" if hatch else c, edgecolor=c, hatch=hatch, lw=1.6, label=lab)
                   for _, c, hatch, lab in bars]
        del handles
    if fig_title:
        fig.suptitle(fig_title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if fig_title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rollout(root, pair, sc, cfg, path, label="Figure 8.2"):
    import matplotlib.pyplot as plt
    held, ind = pair
    k = cfg.evaluation.seeds[0]
    s0 = held.seeds[0]
    tr = {f"DQN trained on all 5 (seed {s0})": (pd.read_csv(root / ind.id / f"seed{s0}" / "traces" / f"{ind.id}__{sc}__{k}.csv"),
                                               dict(color=COLORS["dqn"], lw=1.4, ls="-")),
          f"DQN, {sc} unseen (seed {s0})": (pd.read_csv(root / held.id / f"seed{s0}" / "traces" / f"{held.id}__{sc}__{k}.csv"),
                                           dict(color="#0b4f0b", lw=1.8, ls=(0, (4, 1.5)))),
          "threshold": (pd.read_csv(root / BASELINE_DIR / "traces" / f"threshold__{sc}__{k}.csv"),
                        dict(color=COLORS["threshold"], lw=1.3, ls="--"))}
    cl = cfg.cluster
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)
    first = next(iter(tr.values()))[0]
    h = first["hour"]
    axes[0].fill_between(h, 0, first["demand"], color="#d9d9d4", lw=0, label="demand (req/s)")
    for lab, (t, st) in tr.items():
        axes[0].step(h, t["servers"] * cl.server_capacity * cl.sla_util, where="post", label=f"{lab}: SLA capacity", **st)
        axes[1].plot(h, t["cpu_util"].clip(upper=1.5), label=f"{lab}", **{**st, "lw": st["lw"] * 0.8})
        axes[2].plot(h, t["reward"].cumsum(), label=f"{lab} (total {t['reward'].sum():.1f}, "
                                                    f"SLA {100 * t['sla_violation'].mean():.1f} %)", **st)
    axes[1].axhline(cl.sla_util, color=INK, lw=1, ls=":")
    axes[1].text(h.iloc[-1], cl.sla_util + 0.02, "SLA 0.85", ha="right", va="bottom", fontsize=8, color=INK)
    for ax, lab, loc in zip(axes, ("req/s", "CPU load (clipped 1.5)", "cumulative reward (balanced)"),
                            ("upper left", "upper left", "lower left")):
        ax.set_ylabel(lab)
        tq.style(ax)
        ax.legend(loc=loc, frameon=False, fontsize=8, ncol=2)
    axes[2].set_xlabel("hour of day")
    axes[0].set_title(f"{label} — '{sc}' test trace {k} (held out): DQN trained with and without '{sc}' vs threshold",
                      loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
