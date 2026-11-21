"""Module 9: tables and figures for the reward-design study (proposal RQ4).

Reads results/experiments/ (written by scripts/run_experiments.py). The study is every registry
experiment trained on all five scenarios: each agent under cost_focused, balanced and sla_focused
(lambda = w_sla = w_drop = 0.25 / 1 / 4; everything else fixed). Baselines come from the same test traces
(results/experiments/_baselines). Every number is on the test seeds (2**30 + i).

Outputs (under --out, default results/):
  tables/reward_tables.md        Tables 9.1-9.7 (Markdown, for the report)
  tables/reward_summary.csv      agents (mean +- std over training seeds) and baselines (over traces)
  tables/reward_cross.csv        cross-scoring: trained under A, scored under B
  tables/reward_diagonal.csv     paired check of the diagonal (Table 9.4)
  tables/reward_vs_baselines.csv paired agent - baseline differences (Table 9.5)
  tables/reward_reference.csv    oracle / lag1 / static_min allocations per trace (Table 9.7)
  figures/reward_frontier.png    Figure 9.1  cost-SLA operating points per preset
  figures/reward_rollout_peak.png Figure 9.2 one peak test day under each training preset
  figures/reward_curves.png      Figure 9.3  validation return during training, per preset

Usage:  python scripts/report_reward_study.py [--root results/experiments] [--out results]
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

import train_q_learning as tq  # noqa: E402  (fmt, md_table, style, INK, MUTED)
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.evaluation import summarize  # noqa: E402
from autoscale_rl.experiments import (BASELINE_DIR, DEFAULT_REGISTRY, DEFAULT_ROOT, load_registry,  # noqa: E402
                                      load_results, paired_difference, per_trace, summarize_over_seeds)
from autoscale_rl.reward_study import (check_preset_consistency, complete_agents, cross_scores,  # noqa: E402
                                       diagonal_check, exchange_rate_table, preset_order, reference_allocations,
                                       return_env_gap,
                                       study_specs)

# Same validated palette as Module 8 (agent = hue; baselines keep their Module 5/8 hues).
COLORS = {"dqn": "#008300", "q_learning": "#2a78d6", "threshold": "#eb6834", "static": "#1baf7a"}
LABEL = {"dqn": "DQN", "q_learning": "Q-Learning"}
SHORT = {"cost_focused": "cost", "balanced": "balanced", "sla_focused": "SLA"}
MARKER = {"cost_focused": "v", "balanced": "o", "sla_focused": "^"}
BASELINES = [("threshold", "threshold (no training)"),
             ("static_p95_pooled", "static_p95 pooled (one size for all scenarios)"),
             ("static_p95", "static_p95 per-scenario (knows label)")]
INK, MUTED = tq.INK, tq.MUTED
OP_METRICS = [("sla_pct", "SLA %", 2), ("dropped_pct", "dropped %", 2), ("mean_servers", "mean servers", 2),
              ("over_pct", "over-prov. %", 1), ("scaling_actions", "scaling actions/day", 1),
              ("reversal_pct", "undone next step %", 0)]


def lam(cfg, p):
    return cfg.reward.presets[p].w_sla


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    check_preset_consistency(cfg)
    presets = preset_order(cfg)
    study = study_specs(load_registry(a.registry), cfg)
    root, out = Path(a.root), Path(a.out)
    study = {k: v for k, v in study.items() if (root / v.id / "summary.csv").exists()}
    agents = complete_agents(study, presets)
    if not agents:
        raise SystemExit("no agent has finished experiments for every preset; run scripts/run_experiments.py first")
    study = {k: v for k, v in study.items() if k[0] in agents}
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    res = {r.id: load_results(root, r.id) for r in study.values()}
    agent_ep = pd.concat([r["episodes"] for r in res.values()], ignore_index=True)
    base_ep = pd.read_csv(root / BASELINE_DIR / "episodes.csv")
    base_ep = base_ep[base_ep.policy.isin([b for b, _ in BASELINES])]
    metrics = ["return_env"] + [f"return_{p}" for p in presets] + [m for m, _, _ in OP_METRICS]
    summ = pd.concat([summarize_over_seeds(agent_ep, metrics), summarize(base_ep, metrics=metrics)],
                     ignore_index=True)
    summ.to_csv(out / "tables" / "reward_summary.csv", index=False)
    S = summ.set_index(["policy", "scenario"])
    scen = list(cfg.evaluation.scenarios)
    n_tr = len(cfg.evaluation.seeds)
    md = []

    # ---- Table 9.1: presets and consistency checks
    ex = exchange_rate_table(cfg)
    gap = return_env_gap(agent_ep)
    t1 = [[r.preset, f"{r.w_sla:g}", f"{r.w_drop:g}", f"{r.w_cost:g} / {r.w_over:g} / {r.w_chg:g}",
           f"{r.server_steps_per_sla_step:g}"] for r in ex.itertuples()]
    md.append("**Table 9.1 — The three reward presets (one factor: λ = w_sla = w_drop)**. Efficiency weights are "
              "the same in all presets. Exchange rate = server-steps one SLA-violation step is worth "
              f"(λ·N_max / w_cost, N_max = {cfg.cluster.max_servers}). Checks: YAML presets = code presets "
              f"(the weights used to re-score rollouts); max |return_env − return_<training preset>| over all "
              f"agent test episodes = {gap:.1e}.\n\n" +
              tq.md_table(["preset", "w_sla (λ)", "w_drop (λ)", "w_cost / w_over / w_chg", "server-steps per SLA step"],
                          t1))

    # ---- Table 9.2: operating point per training preset (pooled)
    t2 = []
    for agent in agents:
        for p in presets:
            r = S.loc[(study[(agent, p)].id, "all")]
            t2.append([LABEL[agent], f"{p} (λ {lam(cfg, p):g})", tq.fmt(r["return_env_mean"], r["return_env_std"], 1)]
                      + [tq.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, _, d in OP_METRICS])
    for b, lab in BASELINES:
        r = S.loc[(b, "all")]
        t2.append([lab, "—", "—"] + [tq.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, _, d in OP_METRICS])
    md.append(f"**Table 9.2 — What each training preset produces** (all 5 scenarios pooled, {len(scen) * n_tr} test "
              "traces; agents: mean ± std over 3 training seeds, each seed averaged over the traces; baselines: "
              "mean ± std over traces. 'R own' = return under the preset the agent was trained with; returns "
              "under different presets are not comparable across rows — Table 9.3 compares them per column.)\n\n" +
              tq.md_table(["agent", "trained under", "R own"] + [lab for _, lab, _ in OP_METRICS], t2))

    # ---- Table 9.3: cross-scoring
    cross = cross_scores(agent_ep, study, presets)
    cross.to_csv(out / "tables" / "reward_cross.csv", index=False)
    C = cross.set_index(["agent", "trained"])
    overall = {p: max([(C.loc[(ag, t), f"{p}_mean"], f"{ag}/{t}") for ag in agents for t in presets] +
                      [(S.loc[(b, "all"), f"return_{p}_mean"], b) for b, _ in BASELINES])[1] for p in presets}
    t3 = []
    for agent in agents:
        best = {p: max(presets, key=lambda t: C.loc[(agent, t), f"{p}_mean"]) for p in presets}
        for t in presets:
            cells = []
            for p in presets:
                c = tq.fmt(C.loc[(agent, t), f"{p}_mean"], C.loc[(agent, t), f"{p}_std"], 1)
                c = f"**{c}**" if best[p] == t else c
                cells.append(c + (" ★" if overall[p] == f"{agent}/{t}" else ""))
            t3.append([LABEL[agent], f"{t} (λ {lam(cfg, t):g})"] + cells)
    for b, lab in BASELINES:
        t3.append([lab, "—"] + [tq.fmt(S.loc[(b, "all"), f"return_{p}_mean"], S.loc[(b, "all"), f"return_{p}_std"], 1)
                                + (" ★" if overall[p] == b else "") for p in presets])
    md.append("**Table 9.3 — Cross-scoring: trained under one preset (rows), scored under each preset (columns)** "
              f"(pooled {len(scen) * n_tr} test traces; every rollout is re-scored, so the rows are the same "
              "rollouts in every column; mean ± std over training seeds, baselines over traces). **Bold** = best "
              "of that agent's three trainings in the column; ★ = best policy overall in the column. Read down a "
              "column: scales differ between columns.\n\n" +
              tq.md_table(["agent", "trained under"] + [f"scored: {p}" for p in presets], t3))

    # ---- Table 9.4: diagonal, paired
    diag = diagonal_check(agent_ep, study, presets, agents)
    diag.to_csv(out / "tables" / "reward_diagonal.csv", index=False)
    t4, seen = [], set()
    for r in diag.itertuples():
        first = (r.agent, r.scored) not in seen
        seen.add((r.agent, r.scored))
        t4.append([LABEL[r.agent] if first else "", r.scored if first else "", f"{r.scored} − {r.other_trained}",
                   f"{r.mean:+.1f}", f"{r.median:+.1f}", f"[{r.lo:+.1f}, {r.hi:+.1f}]", f"{r.wins}/{r.n}",
                   f"**{r.verdict}**" if first else ""])
    md.append("**Table 9.4 — Is the agent trained under preset B the best of its three trainings when scored "
              "under B?** (paired by test trace, each training averaged over its 3 seeds; 95 % t-interval over "
              f"{len(scen) * n_tr} traces; 'better' = traces where the own-preset training scores strictly higher; "
              "verdict per (agent, B): best = highest mean; tie = a competitor is higher but the interval includes "
              "0; exception = a competitor is significantly higher)\n\n" +
              tq.md_table(["agent", "scored under B", "trained under", "mean diff", "median diff", "95 % CI",
                           "better", "verdict"], t4))

    # ---- Table 9.5: each agent under its own preset vs the baselines, pooled and per scenario
    vs_rows, t5 = [], []
    all_ep = pd.concat([agent_ep, base_ep], ignore_index=True)
    for p in presets:
        for agent in agents:
            own = study[(agent, p)].id
            pt = per_trace(all_ep, f"return_{p}")
            for b in ("threshold", "static_p95_pooled"):
                d = paired_difference(pt[own], pt[b])
                per_sc = {sc: float((pt.loc[sc, own] - pt.loc[sc, b]).mean()) for sc in scen}
                vs_rows.append({"scored": p, "agent": agent, "experiment": own, "vs": b, **d,
                                **{f"mean_{sc}": v for sc, v in per_sc.items()}})
                t5.append([p, f"{LABEL[agent]} ({SHORT[p]})", b, f"{d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]",
                           f"{d['wins']}/{d['n']}"] + [f"{per_sc[sc]:+.1f}" for sc in scen])
    pd.DataFrame(vs_rows).to_csv(out / "tables" / "reward_vs_baselines.csv", index=False)
    md.append("**Table 9.5 — Each agent trained under preset B against the baselines, scored under B** (paired "
              f"by trace; pooled: mean and 95 % t-interval over {len(scen) * n_tr} traces, 'better' = traces "
              "with strictly higher return; per scenario: mean paired difference over its 10 traces)\n\n" +
              tq.md_table(["scored under B", "agent (trained under B)", "vs", "pooled diff [95 % CI]", "better"]
                          + [f"Δ {sc}" for sc in scen], t5))

    # ---- Table 9.6: per-scenario operating points
    t6 = []
    for agent in agents:
        for p in presets:
            pol = study[(agent, p)].id
            t6.append([LABEL[agent], SHORT[p]] + [f"{S.loc[(pol, sc), 'sla_pct_mean']:.1f} / "
                                                  f"{S.loc[(pol, sc), 'mean_servers_mean']:.2f}" for sc in scen])
    for b, lab in BASELINES[:2]:
        t6.append([b, "—"] + [f"{S.loc[(b, sc), 'sla_pct_mean']:.1f} / {S.loc[(b, sc), 'mean_servers_mean']:.2f}"
                              for sc in scen])
    md.append("**Table 9.6 — Operating point per scenario: SLA % / mean servers** (10 test traces per scenario; "
              "agents: mean over 3 training seeds)\n\n" + tq.md_table(["agent", "trained under"] + scen, t6))

    # ---- Table 9.7: hand-made reference allocations under each preset (same test traces)
    ref = reference_allocations(cfg)
    ref.to_csv(out / "tables" / "reward_reference.csv", index=False)
    rg = ref.groupby("policy", sort=False)
    t7 = []
    for name, lab in (("oracle", "oracle: required(d_t), clairvoyant (not a policy)"),
                      ("lag1", "lag1: required(d_{t−1}), one step late"),
                      ("static_min", f"static_min: {cfg.cluster.min_servers} server all day")):
        g = rg.get_group(name)
        t7.append([lab, f"{g.sla_pct.mean():.2f}", f"{g.dropped_pct.mean():.2f}", f"{g.mean_servers.mean():.2f}"]
                  + [f"{g[f'return_{p}'].mean():.1f}" for p in presets])
    for agent in agents:
        r = C.loc[(agent, presets[0])]
        t7.append([f"{LABEL[agent]} trained under {presets[0]} (Table 9.3)",
                   f"{S.loc[(study[(agent, presets[0])].id, 'all'), 'sla_pct_mean']:.2f}",
                   f"{S.loc[(study[(agent, presets[0])].id, 'all'), 'dropped_pct_mean']:.2f}",
                   f"{S.loc[(study[(agent, presets[0])].id, 'all'), 'mean_servers_mean']:.2f}"]
                  + [f"{r[f'{p}_mean']:.1f}" for p in presets])
    md.append("**Table 9.7 — Reference allocations on the same test traces, scored under each preset** (mean over "
              f"{len(scen) * n_tr} traces; computed with the simulator directly, step 0 counted as 'hold'). Under "
              f"{presets[0]} the cheapest cluster beats the zero-violation oracle: that preset's optimum is to "
              "under-serve.\n\n" +
              tq.md_table(["allocation", "SLA %", "dropped %", "mean servers"] + [f"R {p}" for p in presets], t7))

    (out / "tables" / "reward_tables.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    if a.no_plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    fig_frontier(S, study, agents, presets, scen, cfg, out / "figures" / "reward_frontier.png")
    fig_rollout(root, study, agents, presets, cfg, "peak", out / "figures" / "reward_rollout_peak.png")
    fig_curves(res, study, agents, presets, cfg, out / "figures" / "reward_curves.png")
    print(f"figures -> {out / 'figures'}")


# --------------------------------------------------------------------------- figures
def label_groups(points, tol_x: float = 0.3, tol_y: float = 0.6):
    """Group (x, y, key) points that lie within (tol_x, tol_y) of the first point of a group, so that
    near-coincident points share one label. Returns [(x of the group's first point, max y, [keys])].
    Module 10 (Figure 9.1 label fix): DQN λ 1 and λ 4 sit at about (8.1, 3.5 %)."""
    groups: list[list] = []
    for x, y, k in points:
        for g in groups:
            if abs(x - g[0]) <= tol_x and abs(y - g[1]) <= tol_y:
                g[2].append(k)
                g[3] = max(g[3], y)
                break
        else:
            groups.append([x, y, [k], y])
    return [(g[0], g[3], g[2]) for g in groups]


FRONTIER_TITLE = ("Figure 9.1 — Cost–SLA operating points of each agent under the three training presets "
                  "(test traces; whiskers: std over training seeds; lower-left is better)")


def fig_frontier(S, study, agents, presets, scen, cfg, path, fig_title: str | None = FRONTIER_TITLE):
    """Panel 1: pooled, full range (shows the cost_focused collapse). Panel 2: pooled, zoomed on the
    presets with lambda >= 1. Panels 3-7: per scenario, same zoom; off-scale points are listed as text."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    panels = [("all", False), ("all", True)] + [(sc, True) for sc in scen]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.4))
    axes.flat[-1].axis("off")
    zoom_presets = [p for p in presets if lam(cfg, p) >= 1]
    for ax, (sc, zoom) in zip(axes.flat, panels):
        shown = zoom_presets if zoom else presets
        off = []
        for agent in agents:
            pts = {p: S.loc[(study[(agent, p)].id, sc)] for p in presets}
            ax.plot([pts[p]["mean_servers_mean"] for p in shown], [pts[p]["sla_pct_mean"] for p in shown],
                    color=COLORS[agent], lw=2, zorder=2)
            for p in presets:
                r = pts[p]
                if p not in shown:
                    off.append(f"{LABEL[agent]} {SHORT[p]}: SLA {r['sla_pct_mean']:.0f} %, {r['mean_servers_mean']:.1f} servers")
                    continue
                ax.errorbar(r["mean_servers_mean"], r["sla_pct_mean"], xerr=r["mean_servers_std"],
                            yerr=r["sla_pct_std"], fmt="none", ecolor=COLORS[agent], elinewidth=0.8, alpha=0.6,
                            zorder=2)
                ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=80, marker=MARKER[p], color=COLORS[agent],
                           edgecolor="white", linewidth=1.5, zorder=3)
            if sc == "all":
                # Module 10 fix: points of one agent that (almost) coincide get ONE label ("DQN λ 1 / λ 4")
                # instead of overlapping labels.
                label_off = {("dqn", True): (2, -62), ("q_learning", True): (8, 6), ("dqn", False): (8, 6),
                             ("q_learning", False): (8, 6)}
                labelled = shown if zoom else [presets[0]]
                for x, y, ps in label_groups([(pts[p]["mean_servers_mean"], pts[p]["sla_pct_mean"], p)
                                              for p in labelled]):
                    ax.annotate(f"{LABEL[agent]} " + " / ".join(f"λ {lam(cfg, p):g}" for p in ps), (x, y),
                                xytext=label_off[(agent, zoom)], textcoords="offset points", fontsize=8, color=INK,
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=5)
                                if (agent, zoom) == ("dqn", True) else None)
        for b, mk, fill in (("threshold", "X", True), ("static_p95_pooled", "s", False), ("static_p95", "s", True)):
            r = S.loc[(b, sc)]
            c = COLORS["threshold" if b == "threshold" else "static"]
            ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=80, marker=mk,
                       facecolor=c if fill else "white", edgecolor=c, linewidth=1.6, zorder=3)
        if off:
            ax.text(0.98, 0.97, "off-scale (cost_focused):\n" + "\n".join(off), transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=MUTED)
        title = "all 5 scenarios — full range" if (sc == "all" and not zoom) else (
            "all 5 scenarios — λ 1 and 4 only" if sc == "all" else f"{sc} — λ 1 and 4 only")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("mean servers (cost)")
        ax.set_ylabel("SLA-violation steps (%)")
        ax.margins(x=0.1, y=0.15)
        ax.set_ylim(bottom=-0.5)
        if zoom:
            ax.set_ylim(top=max(ax.get_ylim()[1], 4) * 1.35)       # room for the off-scale note
        tq.style(ax)
    handles = ([Line2D([], [], color=COLORS[a], lw=2, label=f"{LABEL[a]} (line joins its presets)") for a in agents]
               + [Line2D([], [], color=MUTED, marker=MARKER[p], ls="none", ms=8,
                         label=f"trained under {p} (λ {lam(cfg, p):g})") for p in presets]
               + [Line2D([], [], color=COLORS["threshold"], marker="X", ls="none", ms=8, label="threshold"),
                  Line2D([], [], markeredgecolor=COLORS["static"], markerfacecolor="white", marker="s", ls="none",
                         ms=8, label="static_p95 pooled"),
                  Line2D([], [], color=COLORS["static"], marker="s", ls="none", ms=8,
                         label="static_p95 per-scenario (knows label)")])
    axes.flat[-1].legend(handles=handles, loc="center left", frameon=False, fontsize=9)
    if fig_title:
        fig.suptitle(fig_title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if fig_title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rollout(root, study, agents, presets, cfg, sc, path, fig_title: str | None = "default"):
    import matplotlib.pyplot as plt
    k = cfg.evaluation.seeds[0]
    cl = cfg.cluster
    fig, axes = plt.subplots(len(presets), 1, figsize=(12, 3.1 * len(presets)), sharex=True, sharey=True)
    thr = pd.read_csv(root / BASELINE_DIR / "traces" / f"threshold__{sc}__{k}.csv")
    for ax, p in zip(axes, presets):
        h = thr["hour"]
        ax.fill_between(h, 0, thr["demand"], color="#d9d9d4", lw=0, label="demand (req/s)")
        ax.step(h, thr["servers"] * cl.server_capacity * cl.sla_util, where="post", color=COLORS["threshold"],
                lw=1.2, ls="--", label=f"threshold (SLA {100 * thr['sla_violation'].mean():.1f} %, "
                                       f"{thr['servers'].mean():.2f} servers)")
        for agent, st in (("dqn", "-"), ("q_learning", (0, (4, 1.5)))):
            r = study[(agent, p)]
            s0 = r.seeds[0]
            t = pd.read_csv(root / r.id / f"seed{s0}" / "traces" / f"{r.id}__{sc}__{k}.csv")
            ax.step(t["hour"], t["servers"] * cl.server_capacity * cl.sla_util, where="post", color=COLORS[agent],
                    lw=1.6, ls=st, label=f"{LABEL[agent]} (SLA {100 * t['sla_violation'].mean():.1f} %, "
                                         f"{t['servers'].mean():.2f} servers)")
        ax.set_title(f"trained under {p} (λ {lam(cfg, p):g}) — training seed {study[(agents[0], p)].seeds[0]}",
                     loc="left", fontsize=10)
        ax.set_ylabel("req/s")
        ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
        tq.style(ax)
    axes[-1].set_xlabel("hour of day")
    tq.hour_axis(axes[-1])
    if fig_title == "default":
        fig_title = (f"Figure 9.2 — '{sc}' test trace {k}: demand and SLA capacity (servers × {cl.server_capacity:g} × "
                     f"{cl.sla_util:g}) under each training preset")
    if fig_title:
        fig.suptitle(fig_title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if fig_title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


CURVES_TITLE = ("Figure 9.3 — Greedy validation return during training (validation seeds, all scenarios pooled; "
                "mean ± std over 3 training seeds; y-scales differ by preset)")


def fig_curves(res, study, agents, presets, cfg, path, fig_title: str | None = CURVES_TITLE):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(presets), figsize=(15, 4.2))
    for ax, p in zip(axes, presets):
        for agent in agents:
            r = study[(agent, p)]
            v = res[r.id]["validation"]
            v = v[v.scenario == "all"]
            piv = v.pivot_table(index="episode", columns="train_seed", values="return_env_mean")
            x = piv.index / r.episodes
            m, sd = piv.mean(axis=1), piv.std(axis=1, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=COLORS[agent], alpha=0.18, lw=0)
            ax.plot(x, m, color=COLORS[agent], lw=2, marker="o", ms=2.5,
                    label=f"{LABEL[agent]} ({r.episodes} episodes)")
        ax.set_title(f"trained and validated under {p} (λ {lam(cfg, p):g})", loc="left", fontsize=10)
        ax.set_xlabel("fraction of training episodes")
        ax.set_ylabel(f"validation return ({SHORT[p]})")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        tq.style(ax)
    if fig_title:
        fig.suptitle(fig_title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if fig_title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
