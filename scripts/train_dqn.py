"""Module 7: train the DQN agent, then compare it with Q-Learning and the baselines on test traces.

For every training seed: train on varied training traces (balanced preset by default) with greedy
validation on validation seeds (2**30 + 2**20 + i), save the agent, then evaluate the greedy agent
on the held-out test traces (evaluation.seeds = 2**30 + i) with the Module 5 harness. The Module 6
Q-Learning agents (results/agents/q_learning/tb<k>_seed<s>, written by train_q_learning.py) and the
baselines are evaluated on the same traces, so every policy sees identical demand.

Outputs (under --out, default results/):
  agents/dqn/seed<s>/{q_network.pt, agent.json}
  tables/dqn_history.csv, dqn_validation.csv       training log and validation summaries
  tables/dqn_episodes.csv                          test episodes: DQN + Q-Learning (per seed) + baselines
  tables/dqn_summary.csv                           agents: mean +- std over training seeds; baselines: over traces
  tables/dqn_tables.md                             Tables P-V in Markdown
  traces/dqn/*.csv                                 per-step test traces used in the rollout figures
  figures/dqn_*.png                                6 figures

Usage:  python scripts/train_dqn.py [--episodes N] [--seeds 0 1 2] [--eval-every 50] [--jobs 4]
Original implementation; table and plot helpers are imported from scripts/train_q_learning.py.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_q_learning as tq  # noqa: E402  (helpers: fmt, md_table, agent_summary, style, colours)
from autoscale_rl.agents import QLearningAgent  # noqa: E402
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.env import env_from_config  # noqa: E402
from autoscale_rl.evaluation import evaluate, evaluate_many, summarize  # noqa: E402
from autoscale_rl.observation import build_observation  # noqa: E402
from autoscale_rl.policies.baselines import make_baselines  # noqa: E402
from autoscale_rl.reward import REWARD_PRESETS  # noqa: E402
from autoscale_rl.training import train  # noqa: E402

AGENT, QL = "dqn", "q_learning"
# Palette slot 6 (green) for DQN. Validated with scripts/validate_palette.js (dataviz skill) in the plotting
# order dqn, q_learning, threshold, static_p95: adjacent CVD dE >= 9.2, normal-vision >= 27.6. Green vs
# threshold orange is close for protan readers when not adjacent, so threshold keeps a dashed line / square marker.
tq.COLORS[AGENT] = "#008300"
COLORS, INK, MUTED = tq.COLORS, tq.INK, tq.MUTED
LABEL = {AGENT: "DQN", QL: "Q-Learning", "threshold": "threshold", "static_p95": "static_p95",
         "static_max": "static_max", "random": "random"}
T_CRIT = {9: 2.262, 49: 2.010}   # two-sided 95 % t quantiles for the paired comparisons (10 / 50 traces)


def run_one(config_path: str, seed: int, n_episodes: int, preset: str | None, out: str, eval_every: int):
    import torch
    torch.set_num_threads(1)
    from autoscale_rl.agents import DQNAgent
    cfg = load_config(config_path)
    env = env_from_config(cfg, reward_preset_name=preset)
    agent = DQNAgent.for_env(env, cfg.dqn, seed=seed, name=AGENT)
    res = train(agent, env, n_episodes, seed, eval_every=eval_every,
                val_seeds=cfg.training.val_seeds, val_scenarios=cfg.evaluation.scenarios)
    adir = Path(out) / "agents" / "dqn" / f"seed{seed}"
    agent.save(adir)
    for df in (res.history, res.validation):
        df.insert(0, "train_seed", seed)
        df.insert(0, "agent", AGENT)
    return {"seed": seed, "dir": str(adir), "history": res.history, "validation": res.validation,
            "seconds": res.seconds, "grad_steps": agent.grad_steps, "env_steps": agent.env_steps,
            "n_parameters": agent.n_parameters}


# ------------------------------------------------------------------ diagnostics
def decision_rows(tr: pd.DataFrame) -> pd.DataFrame:
    """(observed load at decision time, action) pairs: the decision at row i saw row i-1's load."""
    return pd.DataFrame({"util": tr["cpu_util"].to_numpy()[:-1], "action": tr["action"].to_numpy()[1:]})


def violation_runs(tr: pd.DataFrame) -> list[int]:
    v = tr["sla_violation"].to_numpy(bool)
    runs, n = [], 0
    for x in v:
        if x:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs


def diagnostics(traces: dict, policies) -> list[list]:
    """traces: {(policy, scenario, workload_seed, train_seed or None): per-step trace}."""
    rows = []
    for p in policies:
        trs = [tr for (pp, sc, k, s), tr in traces.items() if pp == p]
        if not trs:
            continue
        dec = pd.concat([decision_rows(t) for t in trs], ignore_index=True)
        over = dec[dec.util > 1.0 + 1e-9]
        near = dec[(dec.util > 0.85 + 1e-9) & (dec.util <= 1.0 + 1e-9)]
        pct = lambda d, a: 100.0 * (d.action == a).mean() if len(d) else float("nan")  # noqa: E731
        spike = [t for (pp, sc, k, s), t in traces.items() if pp == p and sc == "spike"]
        spike_runs = sum((violation_runs(t) for t in spike), [])
        sp = pd.concat(spike, ignore_index=True)
        sla = sp["sla_violation"].to_numpy(bool)
        deep = sla & ((sp["required_servers"] - sp["servers"]).to_numpy() >= 2)
        rows.append([LABEL.get(p, p), f"{100 * len(over) / len(dec):.1f}",
                     f"{pct(over, 2):.0f} / {pct(over, 1):.0f} / {pct(over, 0):.0f}",
                     f"{pct(near, 2):.0f} / {pct(near, 1):.0f} / {pct(near, 0):.0f}",
                     f"{100 * deep.mean():.1f} / {100 * (sla & ~deep).mean():.1f}",
                     f"{np.mean(spike_runs):.1f}" if spike_runs else "0", f"{max(spike_runs) if spike_runs else 0}"])
    return rows


def paired(per_trace: pd.DataFrame, a: str, b: str, metric: str, scen) -> list[list]:
    """DQN minus other policy on identical traces: mean, 95 % t-interval, traces where DQN is better."""
    out = []
    for sc in list(scen) + ["all"]:
        x = per_trace if sc == "all" else per_trace[per_trace.scenario == sc]
        d = (x[a] - x[b]).to_numpy()
        n = len(d)
        half = T_CRIT.get(n - 1, 1.96) * d.std(ddof=1) / np.sqrt(n)
        out.append([sc, f"{d.mean():+.1f}", f"[{d.mean() - half:+.1f}, {d.mean() + half:+.1f}]", f"{int((d > 0).sum())}/{n}"])
    return out


# ------------------------------------------------------------------ figures
def fig_learning_curve(hist, val, ql_hist, ql_val, base_val, path, rnd_val, n_seeds):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    for h, key, win in ((hist, AGENT, 50), (ql_hist, QL, 100)):
        if h is None or h.empty:
            continue
        piv = h.pivot(index="episode", columns="train_seed", values="return").rolling(win, min_periods=10).mean()
        for s in piv:
            ax.plot(piv.index, piv[s], color=COLORS[key], lw=0.9, alpha=0.3)
        ax.plot(piv.index, piv.mean(axis=1), color=COLORS[key], lw=2, label=f"{LABEL[key]} (mean of seeds)")
    ax.set_title("(a) Training return (rolling mean; ε-greedy)", loc="left", fontsize=11)
    ax.set_xlabel("training episode (1 episode = 1 simulated day)")
    ax.set_ylabel("episode return (balanced)")
    for ax, metric, title, ylab in ((axes[1], "return_env_mean", "(b) Greedy validation return", "mean return per day"),
                                    (axes[2], "sla_pct_mean", "(c) Greedy validation SLA violations",
                                     "SLA-violation steps (%)")):
        for v, key in ((val, AGENT), (ql_val, QL)):
            if v is None or v.empty:
                continue
            g = v[v.scenario == "all"].groupby("episode")[metric]
            m, sd = g.mean(), g.std(ddof=1).fillna(0)
            ax.fill_between(m.index, m - sd, m + sd, color=COLORS[key], alpha=0.15, lw=0)
            ax.plot(m.index, m, color=COLORS[key], lw=2, marker="o", ms=3,
                    label=f"{LABEL[key]} (mean ± std, {n_seeds} seeds)")
        for pol in ("threshold", "static_p95"):
            ax.axhline(base_val.loc[pol, metric], color=COLORS[pol], lw=1.6, ls="--", label=f"{pol} (same validation traces)")
        if metric == "return_env_mean":
            ax.axhline(rnd_val, color=COLORS["random"], lw=1.2, ls=":", label="random")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("training episode")
        ax.set_ylabel(ylab)
    for ax in axes:
        tq.style(ax)
    axes[2].set_ylim(-1, 30)
    handles, labels = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_vs_baselines(summ, path, scenarios, pols):
    import matplotlib.pyplot as plt
    panels = [("sla_pct", "SLA-violation steps (%)"), ("mean_servers", "mean servers"),
              ("scaling_actions", "scaling actions per day"), ("reversal_pct", "changes undone next step (%)"),
              ("return_balanced", "return (balanced)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(19, 4.2))
    x = np.arange(len(scenarios) + 1)
    w = 0.8 / len(pols)
    for ax, (m, lab) in zip(axes, panels):
        for i, p in enumerate(pols):
            r = summ[summ.policy == p].set_index("scenario").loc[list(scenarios) + ["all"]]
            ax.bar(x + (i - (len(pols) - 1) / 2) * w, r[f"{m}_mean"], w * 0.9, yerr=r[f"{m}_std"],
                   color=COLORS[p], label=LABEL[p], error_kw={"lw": 0.8, "ecolor": MUTED, "capsize": 2})
        ax.set_xticks(x, list(scenarios) + ["all"], rotation=30)
        ax.set_title(lab, loc="left", fontsize=11)
        tq.style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(pols), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_tradeoff(summ, agent_eps, path, scenarios):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(scenarios), figsize=(3.4 * len(scenarios), 3.7))
    for ax, sc in zip(axes, scenarios):
        for p in ("threshold", "static_p95", "static_max"):
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=70, color=COLORS[p], label=p,
                       edgecolor="white", lw=1.5, zorder=3, marker="s")
        for key, mk in ((QL, "D"), (AGENT, "o")):
            a = agent_eps[(agent_eps.policy == key) & (agent_eps.scenario == sc)].groupby("train_seed")[
                ["mean_servers", "sla_pct"]].mean()
            ax.scatter(a["mean_servers"], a["sla_pct"], s=28, color=COLORS[key], alpha=0.45, zorder=3, marker=mk,
                       label=f"{LABEL[key]} (each training seed)")
            r = summ[(summ.policy == key) & (summ.scenario == sc)].iloc[0]
            ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=95, color=COLORS[key], edgecolor="white",
                       lw=1.5, zorder=4, marker=mk, label=f"{LABEL[key]} (mean)")
        ax.set_title(sc, loc="left", fontsize=11)
        ax.set_xlabel("mean servers")
        tq.style(ax)
        ax.set_ylim(bottom=-0.5)
    axes[0].set_ylabel("SLA-violation steps (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rollout(trs: dict, cluster, path, title):
    """trs: {policy: per-step trace}; order dqn, q_learning, threshold."""
    import matplotlib.pyplot as plt
    styles = {AGENT: dict(lw=1.8, ls="-"), QL: dict(lw=1.2, ls="-", alpha=0.85), "threshold": dict(lw=1.4, ls="--")}
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    first = next(iter(trs.values()))
    h = first["hour"]
    axes[0].fill_between(h, 0, first["demand"], color="#d9d9d4", lw=0, label="demand (req/s)")
    for p, tr in trs.items():
        st = styles[p]
        axes[0].step(h, tr["servers"] * cluster.server_capacity * cluster.sla_util, where="post",
                     color=COLORS[p], label=f"{LABEL[p]} SLA capacity", **st)
        axes[1].plot(h, tr["cpu_util"].clip(upper=1.5), color=COLORS[p], label=f"{LABEL[p]} CPU load",
                     **{**st, "lw": st["lw"] * 0.8})
        axes[2].step(h, tr["servers"], where="post", color=COLORS[p], label=f"{LABEL[p]} servers", **st)
        axes[3].plot(h, tr["reward"].cumsum(), color=COLORS[p], label=f"{LABEL[p]} (total {tr['reward'].sum():.1f})", **st)
    axes[2].step(h, first["required_servers"], where="post", color=MUTED, lw=1, ls=":", label="required (oracle)")
    axes[1].axhline(cluster.sla_util, color=INK, lw=1, ls=":")
    axes[1].text(h.iloc[-1], cluster.sla_util + 0.02, "SLA 0.85", ha="right", va="bottom", fontsize=8, color=INK)
    for ax, lab in zip(axes, ("req/s", "load (clipped 1.5)", "servers", "cumulative reward")):
        ax.set_ylabel(lab)
        tq.style(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=4)
    axes[3].set_xlabel("hour of day")
    tq.hour_axis(axes[3])
    axes[0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_policy(agent, cfg, path, hour=14.0):
    """Greedy DQN action over (observed load, servers) for falling / flat / rising demand at ``hour``.
    Cells whose demand exceeds the traces' cap (headroom x D_max) never occur and are left blank."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cl, wl, oc = cfg.cluster, cfg.workload, cfg.env.observation
    d_max = cl.max_feasible_demand
    utils = np.round(np.arange(0.01, 2.0, 0.02), 4)
    ns = np.arange(cl.min_servers, cl.max_servers + 1)
    t = int(round(hour * 60 / wl.step_minutes))
    cmap = ListedColormap([tq.ACTION_COLORS[0], tq.ACTION_COLORS[1], tq.ACTION_COLORS[2]])
    trends = (("falling", -0.05), ("flat", 0.0), ("rising", 0.05))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), sharey=True)
    for ax, (name, delta) in zip(axes, trends):
        grid = np.full((len(utils), len(ns)), np.nan)
        for i, u in enumerate(utils):
            for j, n in enumerate(ns):
                d = u * n * cl.server_capacity
                if d > wl.headroom * d_max:
                    continue
                obs = build_observation(int(n), d, max(0.0, d - delta * d_max), t, cl, wl, oc)
                grid[i, j] = agent.act(obs)
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto", origin="lower",
                  extent=(ns[0] - 0.5, ns[-1] + 0.5, 0.0, 2.0), interpolation="nearest")
        ax.axhline(cl.sla_util, color=INK, lw=1, ls=":")
        ax.axhline(1.0, color=INK, lw=0.8, ls="-", alpha=0.5)
        ax.set_xticks(range(cl.min_servers, cl.max_servers + 1, 2))
        ax.set_xlabel("current servers n_t")
        ax.set_title(f"demand trend: {name} ({delta:+.2f} D_max/step), {hour:g}:00", loc="left", fontsize=10)
        ax.set_facecolor("white")
    axes[0].set_ylabel("observed CPU load (dotted 0.85 SLA, solid 1.0)")
    fig.legend([Patch(color=tq.ACTION_COLORS[a]) for a in (0, 1, 2)] + [Patch(facecolor="white", edgecolor=MUTED)],
               ["scale down", "hold", "scale up", "demand above the trace cap (never occurs)"],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--episodes", type=int, default=None, help="default: dqn.n_episodes")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: training.seeds")
    ap.add_argument("--eval-every", type=int, default=None, help="default: training.eval_every")
    ap.add_argument("--preset", default=None, help="reward preset for training (default: env.reward_preset)")
    ap.add_argument("--ql-dir", default=None, help="Module 6 agents (default: <out>/agents/q_learning)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    n_eps = a.episodes or cfg.dqn.n_episodes
    seeds = a.seeds or list(cfg.training.seeds)
    eval_every = cfg.training.eval_every if a.eval_every is None else a.eval_every
    out = Path(a.out)
    ql_dir = Path(a.ql_dir) if a.ql_dir else out / "agents" / "q_learning"
    ql_dirs = {s: ql_dir / f"tb{cfg.env.observation.time_bins}_seed{s}" for s in seeds}
    missing = [str(d) for d in ql_dirs.values() if not (d / "agent.json").exists()]
    if missing:
        sys.exit(f"Q-Learning agents not found: {missing}\nRun `python scripts/train_q_learning.py` (Module 6) first.")
    for sub in ("tables", "figures", "traces/dqn"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    d = cfg.dqn
    print(f"DQN: {n_eps} episodes x seeds {seeds}; preset {a.preset or cfg.env.reward_preset}; hidden {d.hidden_sizes}, "
          f"lr {d.lr}, gamma {d.gamma}, batch {d.batch_size}, train_every {d.train_every}, "
          f"target_update_every {d.target_update_every}, validation every {eval_every}")

    t0 = time.perf_counter()
    jobs = [(a.config, s, n_eps, a.preset, str(out), eval_every) for s in seeds]
    if a.jobs > 1:
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            runs = list(ex.map(run_one, *zip(*jobs)))
    else:
        runs = [run_one(*j) for j in jobs]
    print(f"trained {len(runs)} DQN agents in {time.perf_counter() - t0:.1f} s wall")
    hist = pd.concat([r["history"] for r in runs], ignore_index=True)
    val = pd.concat([r["validation"] for r in runs], ignore_index=True)
    hist.to_csv(out / "tables" / "dqn_history.csv", index=False)
    val.to_csv(out / "tables" / "dqn_validation.csv", index=False)

    # ---- test evaluation: DQN, Q-Learning (Module 6 agents) and baselines on identical traces
    import torch
    torch.set_num_threads(1)
    from autoscale_rl.agents import DQNAgent
    scen, test_seeds = cfg.evaluation.scenarios, cfg.evaluation.seeds
    env = env_from_config(cfg, reward_preset_name=a.preset)
    keep_all = True                                     # every trace kept: diagnostics need per-step data
    base = evaluate_many(make_baselines(cfg), env, scen, test_seeds, keep_traces=keep_all)
    base_val = evaluate_many(make_baselines(cfg), env, scen, cfg.training.val_seeds)
    base_val_summ = summarize(base_val.episodes).query("scenario == 'all'").set_index("policy")
    agent_eps, traces, dqn_agents = [], {}, {}
    for r in runs:
        ag = DQNAgent.load(r["dir"])
        dqn_agents[r["seed"]] = ag
        res = evaluate(ag, env, scen, test_seeds, policy_name=AGENT, keep_traces=keep_all)
        agent_eps.append(res.episodes.assign(train_seed=r["seed"]))
        traces.update({(p, sc, k, r["seed"]): tr for (p, sc, k), tr in res.traces.items()})
    for s, qd in ql_dirs.items():
        ag = QLearningAgent.load(qd)
        ag.check_compatible(env)
        res = evaluate(ag, env, scen, test_seeds, policy_name=QL, keep_traces=keep_all)
        agent_eps.append(res.episodes.assign(train_seed=s))
        traces.update({(p, sc, k, s): tr for (p, sc, k), tr in res.traces.items()})
    agent_eps = pd.concat(agent_eps, ignore_index=True)
    traces.update({(p, sc, k, None): tr for (p, sc, k), tr in base.traces.items()})
    k0 = test_seeds[0]
    for (p, sc, k, s), tr in traces.items():
        if k == k0 and sc in ("spike", "peak") and s in (None, seeds[0]):
            tr.to_csv(out / "traces" / "dqn" / f"{p}__{sc}__{k}.csv", index=False)
    all_eps = pd.concat([agent_eps, base.episodes.assign(train_seed=np.nan)], ignore_index=True)
    all_eps.to_csv(out / "tables" / "dqn_episodes.csv", index=False)

    metrics = ["return_env", "sla_pct", "dropped_pct", "mean_servers", "cost", "mean_cpu_util", "scaling_actions",
               "reversals", "reversal_pct", "futile_requests", "over_pct", "under_pct", "mean_excess_servers",
               "mean_shortfall_servers"] + [f"return_{p}" for p in REWARD_PRESETS]
    a_summ = tq.agent_summary(agent_eps, metrics)
    b_summ = summarize(base.episodes, metrics=metrics)
    b_summ.insert(1, "n_train_seeds", np.nan)
    summ = pd.concat([a_summ, b_summ], ignore_index=True)
    summ.to_csv(out / "tables" / "dqn_summary.csv", index=False)

    # ---- Markdown tables (P-V; Module 6 used I-O)
    md = []
    sweep_csv = out / "tables" / "dqn_sweep.csv"
    if sweep_csv.exists():
        sw = pd.read_csv(sweep_csv)
        g = sw.groupby(["lr", "gamma"])
        best = g.val_return_final.mean().idxmax()
        rows = [[f"{lr:g}", f"{gm:g}" + (" (chosen)" if (lr, gm) == best else ""),
                 fmt_ms(x.val_return_final), f"{x.val_return_last5.mean():.1f}", f"{x.val_sla_pct_final.mean():.2f}",
                 f"{x.val_mean_servers_final.mean():.2f}", f"{x.val_scaling_actions_final.mean():.1f}",
                 f"{x.seconds.mean():.0f}"] for (lr, gm), x in g]
        md.append(f"**Table P — DQN hyper-parameters on validation traces** ({int(sw.episodes.iloc[0])} episodes; "
                  "5 scenarios × 2 validation seeds; mean ± std over training seeds; final = greedy policy at the end)\n\n"
                  + tq.md_table(["lr", "γ", "final validation R", "mean of last 5 points", "SLA %", "mean servers",
                                 "scaling actions", "s per run"], rows))
    rows = []
    for r in runs:
        e = agent_eps[(agent_eps.policy == AGENT) & (agent_eps.train_seed == r["seed"])]
        rows.append([r["seed"], f"{e.return_balanced.mean():.2f}", f"{e.sla_pct.mean():.2f}", f"{e.dropped_pct.mean():.3f}",
                     f"{e.mean_servers.mean():.2f}", f"{e.scaling_actions.mean():.1f}", f"{e.reversal_pct.mean():.0f}",
                     f"{r['grad_steps']}", f"{r['seconds']:.0f}", f"{1000 * r['seconds'] / n_eps:.0f}"])
    md.append("**Table Q — DQN per training seed** (test traces, all scenarios pooled, 50 episodes)\n\n" + tq.md_table(
        ["train seed", "R balanced", "SLA %", "dropped %", "mean servers", "scaling actions", "undone next step %",
         "gradient steps", "train time (s)", "ms per episode"], rows))
    show = [AGENT, QL, "threshold", "static_p95", "static_max"]
    rows = []
    for sc in list(scen) + ["all"]:
        for p in show:
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            rows.append([sc, p] + [tq.fmt(r[f"{m}_mean"], r[f"{m}_std"], dd) for m, dd in
                                   (("sla_pct", 1), ("dropped_pct", 2), ("mean_servers", 2), ("mean_cpu_util", 2),
                                    ("scaling_actions", 1), ("reversal_pct", 0), ("over_pct", 1),
                                    ("mean_excess_servers", 2), ("mean_shortfall_servers", 2))])
    md.append("**Table R — E9 metrics on test traces.** Agents: mean ± std over 3 training seeds (each seed: mean of 10 "
              "traces). Baselines: mean ± std over the 10 traces.\n\n" + tq.md_table(
                  ["scenario", "policy", "SLA %", "dropped %", "mean servers", "mean CPU", "scaling actions",
                   "undone next step %", "over %", "excess srv", "shortfall srv"], rows))
    rows = []
    for sc in list(scen) + ["all"]:
        for p in show + ["random"]:
            r = summ[(summ.policy == p) & (summ.scenario == sc)].iloc[0]
            rows.append([sc, p] + [tq.fmt(r[f"return_{q}_mean"], r[f"return_{q}_std"], 1) for q in REWARD_PRESETS] +
                        [tq.fmt(r["cost_mean"], r["cost_std"], 0)])
    md.append("**Table S — return under each preset and cost (server-steps/day).** Both agents were trained on "
              f"`{a.preset or cfg.env.reward_preset}` only; the other presets re-score the same rollouts.\n\n" +
              tq.md_table(["scenario", "policy"] + [f"R {q}" for q in REWARD_PRESETS] + ["cost"], rows))
    v = val[val.scenario == "all"]
    pts = sorted(set([0, 50, 100, 200, 300, 400, 500, n_eps]) & set(v.episode))
    rows = []
    for ep in pts:
        x = v[v.episode == ep]
        rows.append([ep, tq.fmt(x.return_env_mean.mean(), x.return_env_mean.std(ddof=1), 1),
                     tq.fmt(x.sla_pct_mean.mean(), x.sla_pct_mean.std(ddof=1), 2),
                     tq.fmt(x.mean_servers_mean.mean(), x.mean_servers_mean.std(ddof=1), 2),
                     tq.fmt(x.scaling_actions_mean.mean(), x.scaling_actions_mean.std(ddof=1), 1)])
    ql_val_csv = out / "tables" / "q_learning_validation.csv"
    ql_val = pd.read_csv(ql_val_csv) if ql_val_csv.exists() else None
    if ql_val is not None:
        ql_val = ql_val[ql_val.agent == QL]
        last = ql_val[(ql_val.scenario == "all") & (ql_val.episode == ql_val.episode.max())]
        rows.append([f"*Q-Learning, episode {int(last.episode.iloc[0])}*", tq.fmt(last.return_env_mean.mean(), last.return_env_mean.std(ddof=1), 1),
                     tq.fmt(last.sla_pct_mean.mean(), last.sla_pct_mean.std(ddof=1), 2),
                     tq.fmt(last.mean_servers_mean.mean(), last.mean_servers_mean.std(ddof=1), 2),
                     tq.fmt(last.scaling_actions_mean.mean(), last.scaling_actions_mean.std(ddof=1), 1)])
    for pol in ("threshold", "random"):
        b = base_val_summ.loc[pol]
        rows.append([f"*{pol}*", f"{b.return_env_mean:.1f}", f"{b.sla_pct_mean:.2f}", f"{b.mean_servers_mean:.2f}",
                     f"{b.scaling_actions_mean:.1f}"])
    md.append("**Table T — DQN learning curve on validation traces** (greedy policy, 5 scenarios × "
              f"{cfg.training.val_seeds_per_scenario} validation seeds; mean ± std over training seeds)\n\n" +
              tq.md_table(["episode", "R (balanced)", "SLA %", "mean servers", "scaling actions"], rows))
    rows = diagnostics(traces, [AGENT, QL, "threshold", "static_p95"])
    md.append("**Table U — behaviour diagnostics on test traces** (agents: all 3 training seeds pooled; "
              "decision = action taken after observing the load). Overload = observed load > 1 (demand dropped).\n\n" +
              tq.md_table(["policy", "decisions in overload %", "in overload: up / hold / down %",
                           "load 0.85–1.0: up / hold / down %", "spike SLA % of steps: ≥ 2 servers short / 1 short",
                           "spike: mean SLA-violation run (steps)",
                           "spike: longest run"], rows))
    per_seed = agent_eps.groupby(["policy", "scenario", "workload_seed"])["return_balanced"].mean().unstack("policy")
    per_trace = per_seed.join(base.episodes.pivot_table(index=["scenario", "workload_seed"], columns="policy",
                                                        values="return_balanced")).reset_index()
    vparts = []
    for other in (QL, "threshold", "static_p95"):
        for row in paired(per_trace, AGENT, other, "return_balanced", scen):
            vparts.append([f"DQN − {LABEL[other]}"] + row)
    md.append("**Table V — paired difference in balanced return on identical test traces** (agent return per trace = "
              "mean over its 3 training seeds; 95 % t-interval over traces; positive = DQN better)\n\n" +
              tq.md_table(["comparison", "scenario", "mean diff", "95 % CI", "traces DQN better"], vparts))
    (out / "tables" / "dqn_tables.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    json.dump({"episodes": n_eps, "seeds": seeds, "eval_every": eval_every, "dqn": cfg.dqn.to_dict(),
               "train_seconds": [r["seconds"] for r in runs], "wall_seconds": time.perf_counter() - t0},
              open(out / "tables" / "dqn_run.json", "w"), indent=2)

    if a.no_plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    fig_dir = out / "figures"
    ql_hist_csv = out / "tables" / "q_learning_history.csv"
    ql_hist = pd.read_csv(ql_hist_csv) if ql_hist_csv.exists() else None
    if ql_hist is not None:
        ql_hist = ql_hist[ql_hist.agent == QL]
    fig_learning_curve(hist, val, ql_hist, ql_val, base_val_summ, fig_dir / "dqn_curve.png",
                       base_val_summ.loc["random", "return_env_mean"], len(seeds))
    fig_vs_baselines(summ, fig_dir / "dqn_vs_baselines.png", scen, [AGENT, QL, "threshold", "static_p95"])
    fig_tradeoff(summ, agent_eps, fig_dir / "dqn_tradeoff.png", scen)
    for sc in ("spike", "peak"):
        trs = {AGENT: traces[(AGENT, sc, k0, seeds[0])], QL: traces[(QL, sc, k0, seeds[0])],
               "threshold": traces[("threshold", sc, k0, None)]}
        fig_rollout(trs, cfg.cluster, fig_dir / f"dqn_rollout_{sc}.png",
                    f"DQN vs Q-Learning (training seed {seeds[0]}) vs threshold on '{sc}', test seed 2^30 + {k0 - 2**30}")
    fig_policy(dqn_agents[seeds[0]], cfg, fig_dir / "dqn_policy.png")
    print(f"figures -> {fig_dir}")


def fmt_ms(x: pd.Series, d: int = 1) -> str:
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


if __name__ == "__main__":
    main()
