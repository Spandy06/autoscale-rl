"""Module 6: train the tabular Q-Learning agent, then compare it with the Module 5 baselines.

For every time_bins setting (first = main configuration) and every training seed:
train on varied training traces (balanced preset by default), log the learning curve with greedy
validation on validation seeds (2**30 + 2**20 + i), save the agent, then evaluate the greedy agent
on the held-out test traces (evaluation.seeds = 2**30 + i) with the Module 5 harness, next to the
baselines on the same traces.

Outputs (under --out, default results/):
  agents/q_learning/tb<k>_seed<s>/{q_table.npz, agent.json}
  tables/q_learning_history.csv        one row per training episode (all runs)
  tables/q_learning_validation.csv     validation summaries over training (all runs)
  tables/q_learning_episodes.csv       test episodes: agents (per training seed) + baselines
  tables/q_learning_summary.csv        agent: mean +- std over training seeds; baselines: over traces
  tables/q_learning_tables.md          Tables I-M in Markdown (for the report)
  traces/q_learning/*.csv              per-step test traces used in the rollout figures
  figures/q_learning_*.png             6 figures

Usage:  python scripts/train_q_learning.py [--episodes N] [--seeds 0 1 2] [--time-bins 1 4] [--jobs 4]
Original implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autoscale_rl.agents import QLearningAgent  # noqa: E402
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.env import env_from_config  # noqa: E402
from autoscale_rl.evaluation import evaluate, evaluate_many, summarize  # noqa: E402
from autoscale_rl.observation import TREND_NAMES  # noqa: E402
from autoscale_rl.policies.baselines import make_baselines  # noqa: E402
from autoscale_rl.reward import REWARD_PRESETS  # noqa: E402
from autoscale_rl.training import train  # noqa: E402

# Categorical slots (validated: light mode, adjacent CVD dE >= 9.1; legends + tables carry identity)
COLORS = {"q_learning": "#2a78d6", "threshold": "#eb6834", "static_p95": "#1baf7a",
          "static_max": "#eda100", "random": "#e87ba4"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"
ACTION_COLORS = {0: "#eb6834", 1: "#d9d9d4", 2: "#2a78d6"}
AGENT = "q_learning"


def agent_name(tb: int, main_tb: int) -> str:
    return AGENT if tb == main_tb else f"{AGENT}_tb{tb}"


def make_env(cfg, tb: int, preset: str | None):
    obs = {**cfg.env.observation.to_dict(), "time_bins": tb}
    return env_from_config(cfg, reward_preset_name=preset, observation=obs)


def run_one(config_path: str, tb: int, seed: int, n_episodes: int, preset: str | None, out: str, name: str):
    cfg = load_config(config_path)
    env = make_env(cfg, tb, preset)
    agent = QLearningAgent.for_env(env, cfg.q_learning, seed=seed, name=name)
    res = train(agent, env, n_episodes, seed, eval_every=cfg.training.eval_every,
                val_seeds=cfg.training.val_seeds, val_scenarios=cfg.evaluation.scenarios)
    adir = Path(out) / "agents" / "q_learning" / f"tb{tb}_seed{seed}"
    agent.save(adir)
    for df in (res.history, res.validation):
        df.insert(0, "train_seed", seed)
        df.insert(0, "time_bins", tb)
        df.insert(0, "agent", name)
    return {"tb": tb, "seed": seed, "name": name, "dir": str(adir), "history": res.history,
            "validation": res.validation, "seconds": res.seconds, **agent.coverage()}


# ------------------------------------------------------------------ tables
def fmt(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def agent_summary(episodes: pd.DataFrame, metrics) -> pd.DataFrame:
    """Per (agent, scenario): per-seed means over traces, then mean and std over training seeds (R5)."""
    ep = pd.concat([episodes, episodes.assign(scenario="all")], ignore_index=True)
    per_seed = ep.groupby(["policy", "scenario", "train_seed"], sort=False)[metrics].mean()
    g = per_seed.groupby(level=["policy", "scenario"], sort=False)
    out = pd.concat({"mean": g.mean(), "std": g.std(ddof=1)}, axis=1)
    out.columns = [f"{m}_{s}" for s, m in out.columns]
    out.insert(0, "episodes", ep.groupby(["policy", "scenario"], sort=False).size())
    out.insert(0, "n_train_seeds", g.size())
    return out.reset_index()


# ------------------------------------------------------------------ figures
def hour_axis(ax, hours: float = 24.0, every: int = 3):
    """x-axis of a one-day rollout: ticks every ``every`` hours from 0 to ``hours`` (no '25'), range 0-24.
    Module 12 fix for report Figures 4, 5 and 8 (matplotlib's auto ticks were 0, 5, ..., 25)."""
    ax.set_xticks(range(0, int(hours) + 1, every))
    ax.set_xlim(0, hours)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def fig_learning_curve(hist, val, base_val, path, main_name, rnd_val):
    import matplotlib.pyplot as plt
    h = hist[hist.agent == main_name]
    v = val[(val.agent == main_name) & (val.scenario == "all")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    # (a) training return
    ax = axes[0]
    piv = h.pivot(index="episode", columns="train_seed", values="return").rolling(100, min_periods=20).mean()
    for s in piv:
        ax.plot(piv.index, piv[s], color=COLORS[AGENT], lw=1.0, alpha=0.35)
    ax.plot(piv.index, piv.mean(axis=1), color=COLORS[AGENT], lw=2, label="Q-Learning (mean of seeds)")
    ax2 = ax.twinx()
    ax2.plot(h.groupby("episode")["epsilon"].mean(), color=MUTED, lw=1.2, ls="--")
    ax2.set_ylabel("ε (dashed)", color=MUTED)
    ax2.set_ylim(0, 1.05)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(a) Training return (rolling 100 episodes)", loc="left", fontsize=11)
    ax.set_xlabel("training episode (1 episode = 1 simulated day)")
    ax.set_ylabel("episode return (balanced)")
    # (b)/(c) validation
    for ax, metric, title, ylab in ((axes[1], "return_env_mean", "(b) Greedy validation return", "mean return per day"),
                                    (axes[2], "sla_pct_mean", "(c) Greedy validation SLA violations",
                                     "SLA-violation steps (%)")):
        g = v.groupby("episode")[metric]
        m, sd = g.mean(), g.std(ddof=1).fillna(0)
        ax.fill_between(m.index, m - sd, m + sd, color=COLORS[AGENT], alpha=0.18, lw=0)
        ax.plot(m.index, m, color=COLORS[AGENT], lw=2, marker="o", ms=3, label="Q-Learning (mean ± std, 3 seeds)")
        for pol in ("threshold", "static_p95"):
            y = base_val.loc[pol, metric]
            ax.axhline(y, color=COLORS[pol], lw=1.6, ls="--", label=f"{pol} (same validation traces)")
        if metric == "return_env_mean":
            ax.axhline(rnd_val, color=COLORS["random"], lw=1.2, ls=":", label="random")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("training episode")
        ax.set_ylabel(ylab)
    for ax in list(axes) + [ax2]:
        style(ax) if ax is not ax2 else None
    handles, labels = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_vs_baselines(summ, path, scenarios, pols):
    import matplotlib.pyplot as plt
    panels = [("sla_pct", "SLA-violation steps (%)"), ("mean_servers", "mean servers"),
              ("scaling_actions", "scaling actions per day"), ("return_balanced", "return (balanced)")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    x = np.arange(len(scenarios) + 1)
    w = 0.8 / len(pols)
    for ax, (m, lab) in zip(axes, panels):
        for i, p in enumerate(pols):
            r = summ[summ.policy == p].set_index("scenario").loc[list(scenarios) + ["all"]]
            ax.bar(x + (i - (len(pols) - 1) / 2) * w, r[f"{m}_mean"], w * 0.92, yerr=r[f"{m}_std"],
                   color=COLORS[p], label=p, error_kw={"lw": 0.8, "ecolor": MUTED, "capsize": 2})
        ax.set_xticks(x, list(scenarios) + ["all"], rotation=30)
        ax.set_title(lab, loc="left", fontsize=11)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(pols), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_tradeoff(summ, agent_eps, path, scenarios):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(scenarios), figsize=(3.3 * len(scenarios), 3.6), sharey=False)
    for ax, sc in zip(axes, scenarios):
        for p in ("threshold", "static_p95", "static_max"):
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=70, color=COLORS[p], label=p,
                       edgecolor="white", lw=1.5, zorder=3, marker="s")
        a = agent_eps[agent_eps.scenario == sc].groupby("train_seed")[["mean_servers", "sla_pct"]].mean()
        ax.scatter(a["mean_servers"], a["sla_pct"], s=30, color=COLORS[AGENT], alpha=0.5, zorder=3,
                   label="Q-Learning (each training seed)")
        r = summ[(summ.policy == AGENT) & (summ.scenario == sc)].iloc[0]
        ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=90, color=COLORS[AGENT], edgecolor="white",
                   lw=1.5, zorder=4, label="Q-Learning (mean)")
        ax.set_title(sc, loc="left", fontsize=11)
        ax.set_xlabel("mean servers")
        style(ax)
        ax.set_ylim(bottom=-0.3)
    axes[0].set_ylabel("SLA-violation steps (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rollout(tr_a, tr_t, cluster, path, title):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.5), sharex=True)
    h = tr_a["hour"]
    cap = lambda tr: tr["servers"] * cluster.server_capacity * cluster.sla_util  # noqa: E731
    ax = axes[0]
    ax.fill_between(h, 0, tr_a["demand"], color="#d9d9d4", lw=0, label="demand (req/s)")
    ax.step(h, cap(tr_a), where="post", color=COLORS[AGENT], lw=1.6, label="Q-Learning SLA capacity")
    ax.step(h, cap(tr_t), where="post", color=COLORS["threshold"], lw=1.4, ls="--", label="threshold SLA capacity")
    ax.set_ylabel("req/s")
    ax = axes[1]
    ax.plot(h, tr_a["cpu_util"].clip(upper=1.5), color=COLORS[AGENT], lw=1.2, label="Q-Learning CPU load")
    ax.plot(h, tr_t["cpu_util"].clip(upper=1.5), color=COLORS["threshold"], lw=1.0, alpha=0.8, label="threshold CPU load")
    ax.axhline(cluster.sla_util, color=INK, lw=1, ls=":")
    ax.text(h.iloc[-1], cluster.sla_util + 0.02, "SLA 0.85", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_ylabel("load (clipped 1.5)")
    ax = axes[2]
    ax.step(h, tr_a["servers"], where="post", color=COLORS[AGENT], lw=1.6, label="Q-Learning servers")
    ax.step(h, tr_t["servers"], where="post", color=COLORS["threshold"], lw=1.4, ls="--", label="threshold servers")
    ax.step(h, tr_a["required_servers"], where="post", color=MUTED, lw=1, ls=":", label="required (oracle)")
    ax.set_ylabel("servers")
    ax = axes[3]
    ax.plot(h, tr_a["reward"].cumsum(), color=COLORS[AGENT], lw=1.8,
            label=f"Q-Learning (total {tr_a['reward'].sum():.1f})")
    ax.plot(h, tr_t["reward"].cumsum(), color=COLORS["threshold"], lw=1.6, ls="--",
            label=f"threshold (total {tr_t['reward'].sum():.1f})")
    ax.set_ylabel("cumulative reward")
    ax.set_xlabel("hour of day")
    hour_axis(ax)
    for ax in axes:
        style(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    axes[0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_policy(agent, path, util_edges):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    pol = agent.greedy_policy()[..., 0]          # (util, servers, trend)
    visited = (agent.visits.sum(axis=1) > 0).reshape(agent.discretizer.shape)[..., 0]
    edges = ["0"] + [f"{e:g}" for e in util_edges] + ["∞"]
    ulabels = [f"{a}–{b}" for a, b in zip(edges, edges[1:])]
    cmap = ListedColormap([ACTION_COLORS[0], ACTION_COLORS[1], ACTION_COLORS[2]])
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    nmin = agent.cluster.min_servers
    for k, ax in enumerate(axes):
        data = np.ma.masked_where(~visited[:, :, k], pol[:, :, k])
        ax.set_facecolor("white")
        ax.imshow(data, cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto", origin="lower",
                  extent=(nmin - 0.5, agent.cluster.max_servers + 0.5, -0.5, len(ulabels) - 0.5))
        for (i, j), ok in np.ndenumerate(~visited[:, :, k]):
            if ok:
                ax.text(j + nmin, i, "·", ha="center", va="center", color=MUTED, fontsize=8)
        ax.set_yticks(range(len(ulabels)), ulabels)
        ax.set_xticks(range(nmin, agent.cluster.max_servers + 1, 2))
        ax.set_xlabel("current servers n_t")
        ax.set_title(f"demand trend: {TREND_NAMES[k]}", loc="left", fontsize=11)
    axes[0].set_ylabel("observed CPU load bin")
    fig.legend([Patch(color=ACTION_COLORS[a]) for a in (0, 1, 2)] + [Patch(facecolor="white", edgecolor=MUTED)],
               ["scale down", "hold", "scale up", "never visited (·, acts as hold)"],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--episodes", type=int, default=None, help="default: q_learning.n_episodes")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: training.seeds")
    ap.add_argument("--time-bins", type=int, nargs="+", default=None,
                    help="first value = main configuration; default: env.observation.time_bins")
    ap.add_argument("--preset", default=None, help="reward preset for training (default: env.reward_preset)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    n_eps = a.episodes or cfg.q_learning.n_episodes
    seeds = a.seeds or list(cfg.training.seeds)
    tbs = a.time_bins or [cfg.env.observation.time_bins]
    main_tb = tbs[0]
    out = Path(a.out)
    for sub in ("tables", "figures", "traces/q_learning"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    print(f"Q-Learning: {n_eps} episodes x seeds {seeds} x time_bins {tbs}; preset "
          f"{a.preset or cfg.env.reward_preset}; gamma {cfg.q_learning.gamma}, alpha {cfg.q_learning.alpha}")

    t0 = time.perf_counter()
    jobs = [(a.config, tb, s, n_eps, a.preset, str(out), agent_name(tb, main_tb)) for tb in tbs for s in seeds]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            runs = list(ex.map(run_one, *zip(*jobs)))
    else:
        runs = [run_one(*j) for j in jobs]
    print(f"trained {len(runs)} agents in {time.perf_counter() - t0:.1f} s wall")
    hist = pd.concat([r["history"] for r in runs], ignore_index=True)
    val = pd.concat([r["validation"] for r in runs], ignore_index=True)
    hist.to_csv(out / "tables" / "q_learning_history.csv", index=False)
    val.to_csv(out / "tables" / "q_learning_validation.csv", index=False)

    # ---- evaluation on held-out test traces (same traces for every policy)
    scen, test_seeds = cfg.evaluation.scenarios, cfg.evaluation.seeds
    env = make_env(cfg, main_tb, a.preset)
    keep = [(s, test_seeds[0]) for s in ("spike", "peak")]
    base = evaluate_many(make_baselines(cfg), env, scen, test_seeds, keep_traces=keep)
    base_val = evaluate_many(make_baselines(cfg), env, scen, cfg.training.val_seeds)
    base_val_summ = summarize(base_val.episodes).query("scenario == 'all'").set_index("policy")
    agent_eps, traces, agents = [], {}, {}
    for r in runs:
        ag = QLearningAgent.load(r["dir"])
        e = make_env(cfg, r["tb"], a.preset)
        res = evaluate(ag, e, scen, test_seeds, policy_name=r["name"], keep_traces=keep if r["seed"] == seeds[0] else False)
        agent_eps.append(res.episodes.assign(train_seed=r["seed"], time_bins=r["tb"]))
        traces.update(res.traces)
        agents[(r["tb"], r["seed"])] = ag
    agent_eps = pd.concat(agent_eps, ignore_index=True)
    traces.update(base.traces)
    for (p, sc, k), tr in traces.items():
        tr.to_csv(out / "traces" / "q_learning" / f"{p}__{sc}__{k}.csv", index=False)
    all_eps = pd.concat([agent_eps, base.episodes.assign(train_seed=np.nan, time_bins=np.nan)], ignore_index=True)
    all_eps.to_csv(out / "tables" / "q_learning_episodes.csv", index=False)

    metrics = ["return_env", "sla_pct", "dropped_pct", "mean_servers", "cost", "mean_cpu_util", "scaling_actions",
               "futile_requests", "over_pct", "under_pct", "mean_excess_servers", "mean_shortfall_servers"] + \
              [f"return_{p}" for p in REWARD_PRESETS]
    a_summ = agent_summary(agent_eps, metrics)
    b_summ = summarize(base.episodes, metrics=metrics)
    b_summ.insert(1, "n_train_seeds", np.nan)
    summ = pd.concat([a_summ, b_summ], ignore_index=True)
    summ.to_csv(out / "tables" / "q_learning_summary.csv", index=False)

    # ---- Markdown tables
    md = []
    main = agent_name(main_tb, main_tb)
    rows = []
    for r in runs:
        if r["name"] != main:
            continue
        e = agent_eps[(agent_eps.policy == main) & (agent_eps.train_seed == r["seed"])]
        rows.append([r["seed"], f"{e.return_balanced.mean():.2f}", f"{e.sla_pct.mean():.2f}", f"{e.dropped_pct.mean():.3f}",
                     f"{e.mean_servers.mean():.2f}", f"{e.scaling_actions.mean():.1f}",
                     f"{r['states_visited']}/{r['n_states']}", f"{r['fully_tried_states']}", f"{r['seconds']:.0f}"])
    md.append("**Table I — Q-Learning per training seed (test traces, all scenarios pooled, 50 episodes)**\n\n" + md_table(
        ["train seed", "R balanced", "SLA %", "dropped %", "mean servers", "scaling actions", "states visited",
         "states with all 3 actions tried", "train time (s)"], rows))
    show = [main, "threshold", "static_p95", "static_max"]
    rows = []
    for sc in list(scen) + ["all"]:
        for p in show:
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            rows.append([sc, p] + [fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in
                                   (("sla_pct", 1), ("dropped_pct", 2), ("mean_servers", 2), ("mean_cpu_util", 2),
                                    ("scaling_actions", 1), ("over_pct", 1), ("mean_excess_servers", 2),
                                    ("mean_shortfall_servers", 2))])
    md.append("**Table J — E9 metrics on test traces.** Q-Learning: mean ± std over 3 training seeds (each seed: mean of 10 "
              "traces). Baselines: mean ± std over the 10 traces.\n\n" + md_table(
                  ["scenario", "policy", "SLA %", "dropped %", "mean servers", "mean CPU", "scaling actions",
                   "over %", "excess srv", "shortfall srv"], rows))
    rows = []
    for sc in list(scen) + ["all"]:
        for p in show + ["random"]:
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            rows.append([sc, p] + [fmt(r[f"return_{q}_mean"], r[f"return_{q}_std"], 1) for q in REWARD_PRESETS] +
                        [fmt(r["cost_mean"], r["cost_std"], 0)])
    md.append("**Table K — return under each preset and cost (server-steps/day).** The agent was trained on "
              f"`{a.preset or cfg.env.reward_preset}` only; the other presets re-score the same rollouts.\n\n" +
              md_table(["scenario", "policy"] + [f"R {q}" for q in REWARD_PRESETS] + ["cost"], rows))
    if len(tbs) > 1:
        rows = []
        for tb in tbs:
            nm = agent_name(tb, main_tb)
            r = summ[(summ.policy == nm) & (summ.scenario == "all")].iloc[0]
            vv = val[(val.agent == nm) & (val.scenario == "all") & (val.episode == n_eps)]
            rows.append([tb, agents[(tb, seeds[0])].n_states, fmt(vv.return_env_mean.mean(), vv.return_env_mean.std(ddof=1), 1),
                         fmt(r.return_balanced_mean, r.return_balanced_std, 1), fmt(r.sla_pct_mean, r.sla_pct_std, 2),
                         fmt(r.mean_servers_mean, r.mean_servers_std, 2), fmt(r.scaling_actions_mean, r.scaling_actions_std, 1)])
        md.append("**Table L — time-of-day ablation (pooled; mean ± std over training seeds)**\n\n" + md_table(
            ["time_bins", "states", "validation R (final)", "test R balanced", "test SLA %", "test mean servers",
             "test scaling actions"], rows))
    v = val[(val.agent == main) & (val.scenario == "all")]
    pts = sorted(set([0] + list(range(500, n_eps + 1, 500)) + [n_eps]) & set(v.episode))
    rows = []
    for ep in pts:
        x = v[v.episode == ep]
        rows.append([ep, fmt(x.return_env_mean.mean(), x.return_env_mean.std(ddof=1), 1),
                     fmt(x.sla_pct_mean.mean(), x.sla_pct_mean.std(ddof=1), 2),
                     fmt(x.mean_servers_mean.mean(), x.mean_servers_mean.std(ddof=1), 2),
                     fmt(x.scaling_actions_mean.mean(), x.scaling_actions_mean.std(ddof=1), 1)])
    rows.append(["*threshold*", f"{base_val_summ.loc['threshold', 'return_env_mean']:.1f}",
                 f"{base_val_summ.loc['threshold', 'sla_pct_mean']:.2f}", f"{base_val_summ.loc['threshold', 'mean_servers_mean']:.2f}",
                 f"{base_val_summ.loc['threshold', 'scaling_actions_mean']:.1f}"])
    rows.append(["*random*", f"{base_val_summ.loc['random', 'return_env_mean']:.1f}",
                 f"{base_val_summ.loc['random', 'sla_pct_mean']:.2f}", f"{base_val_summ.loc['random', 'mean_servers_mean']:.2f}",
                 f"{base_val_summ.loc['random', 'scaling_actions_mean']:.1f}"])
    md.append("**Table M — learning curve on validation traces** (greedy policy, 5 scenarios × "
              f"{cfg.training.val_seeds_per_scenario} validation seeds; mean ± std over training seeds)\n\n" +
              md_table(["episode", "R (balanced)", "SLA %", "mean servers", "scaling actions"], rows))
    (out / "tables" / "q_learning_tables.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    json.dump({"episodes": n_eps, "seeds": seeds, "time_bins": tbs, "gamma": cfg.q_learning.gamma,
               "alpha": cfg.q_learning.alpha, "wall_seconds": time.perf_counter() - t0},
              open(out / "tables" / "q_learning_run.json", "w"), indent=2)

    if a.no_plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    fig_dir = out / "figures"
    fig_learning_curve(hist, val, base_val_summ, fig_dir / "q_learning_curve.png", main,
                       base_val_summ.loc["random", "return_env_mean"])
    fig_vs_baselines(summ, fig_dir / "q_learning_vs_baselines.png", scen, [main, "threshold", "static_p95"])
    fig_tradeoff(summ, agent_eps[agent_eps.policy == main], fig_dir / "q_learning_tradeoff.png", scen)
    for sc in ("spike", "peak"):
        k = test_seeds[0]
        fig_rollout(traces[(main, sc, k)], traces[("threshold", sc, k)], cfg.cluster,
                    fig_dir / f"q_learning_rollout_{sc}.png",
                    f"Q-Learning (training seed {seeds[0]}) vs threshold on '{sc}', test seed {k}")
    fig_policy(agents[(main_tb, seeds[0])], fig_dir / "q_learning_policy.png", cfg.env.observation.util_edges)
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
