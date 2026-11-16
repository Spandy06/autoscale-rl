"""Module 5: evaluate the baseline policies on held-out evaluation traces.

Policies (from configs/default.yaml via policies.make_baselines):
  threshold    CPU-threshold rule: up if util > 0.75, down if util < 0.35 (E5)
  static_p95   fixed size per scenario = 95th percentile of the required servers on 20 training traces
  static_max   always N_max servers (R6)
  random       uniform random actions (lower reference)

Every policy runs on the same traces: all 5 scenarios x eval seeds 2**30 .. 2**30 + n - 1.

Outputs (relative to the repo):
  stdout                                       tables E-G (markdown)
  results/tables/baselines_episodes.csv        one row per (policy, scenario, seed), all E9 metrics
  results/tables/baselines_summary.csv         mean and std per (policy, scenario) and pooled ("all")
  results/traces/baselines/*.csv               per-step traces, first eval seed, every policy x scenario
  results/figures/baselines_metrics.png        SLA %, dropped %, mean servers, scaling actions by scenario
  results/figures/baselines_tradeoff.png       servers vs SLA % per scenario (the cost-SLA trade-off)
  results/figures/baselines_capacity.png       demand vs SLA capacity, threshold vs static_p95, all scenarios
  results/figures/baseline_rollout_spike.png   4-panel rollout of the threshold policy on spike

Usage: python scripts/evaluate_baselines.py [--config configs/default.yaml] [--seeds N] [--no-plots]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config
from autoscale_rl.env import env_from_config
from autoscale_rl.evaluation import evaluate_many, summarize
from autoscale_rl.policies import make_baselines
from autoscale_rl.simulator import ACTION_DOWN, ACTION_UP
from autoscale_rl.workloads import eval_seeds

ROOT = Path(__file__).resolve().parent.parent

# Reference palette (dataviz skill, light mode): categorical slots 1-4 in fixed order.
POLICY_COLORS = {"threshold": "#2a78d6", "static_p95": "#eb6834", "static_max": "#1baf7a", "random": "#eda100"}
INK, MUTED, GRID, SURFACE, DEMAND = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb", "#52514e"


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |\n"
    return s


def fmt_ms(summary: pd.DataFrame, metric: str, digits: int = 2) -> pd.Series:
    m, s = summary[f"{metric}_mean"], summary[f"{metric}_std"]
    return [f"{a:.{digits}f} ± {b:.{digits}f}" for a, b in zip(m, s)]


# ------------------------------------------------------------------ plots
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metrics(summary, policies, scenarios, path):
    import matplotlib.pyplot as plt

    panels = [("sla_pct", "SLA-violation steps (%)"), ("dropped_pct", "demand dropped (%)"),
              ("mean_servers", "mean servers"), ("scaling_actions", "scaling actions per day")]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), facecolor=SURFACE)
    width = 0.8 / len(policies)
    x = np.arange(len(scenarios))
    for ax, (metric, title) in zip(axs.flat, panels):
        for i, p in enumerate(policies):
            rows = summary.set_index(["policy", "scenario"]).loc[[(p, s) for s in scenarios]]
            mean, std = rows[f"{metric}_mean"].to_numpy(), rows[f"{metric}_std"].to_numpy()
            ax.bar(x + (i - (len(policies) - 1) / 2) * width, mean, width * 0.88,
                   yerr=[np.minimum(mean, std), std],          # error bar never below zero
                   color=POLICY_COLORS.get(p, MUTED), label=p,
                   error_kw={"elinewidth": 0.8, "ecolor": MUTED, "capsize": 0})
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xticks(x, scenarios)
        _style(ax)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(policies), loc="upper left",
               bbox_to_anchor=(0.01, 0.955))
    fig.suptitle("Baselines on held-out evaluation traces (mean ± std over eval seeds)",
                 fontsize=11, color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_tradeoff(summary, scenarios, path):
    import matplotlib.pyplot as plt

    pols = [p for p in ("threshold", "static_p95", "static_max") if p in set(summary["policy"])]  # <= 3 series
    fig, axs = plt.subplots(1, len(scenarios), figsize=(13, 3.3), sharey=False, facecolor=SURFACE)
    for ax, sc in zip(axs, scenarios):
        for p in pols:
            r = summary[(summary.policy == p) & (summary.scenario == sc)].iloc[0]
            ax.scatter(r["mean_servers_mean"], r["sla_pct_mean"], s=60, color=POLICY_COLORS[p],
                       edgecolor=SURFACE, linewidth=2, zorder=3, label=p)
        ax.set_title(sc, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("mean servers (cost)", fontsize=8, color=MUTED)
        ax.set_xlim(0, 21)
        top = max(1.0, summary[(summary.scenario == sc) & summary.policy.isin(pols)]["sla_pct_mean"].max() * 1.15)
        ax.set_ylim(-0.04 * top, top)
        _style(ax)
    axs[0].set_ylabel("SLA-violation steps (%)", fontsize=8, color=MUTED)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(pols), loc="upper right",
               bbox_to_anchor=(0.995, 0.99))
    fig.suptitle("Cost–SLA trade-off of the baselines (lower-left is better)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_capacity(traces, env, scenarios, seed, path):
    import matplotlib.pyplot as plt

    cl = env.cluster
    fig, axs = plt.subplots(len(scenarios), 1, figsize=(9, 2.0 * len(scenarios)), sharex=True, facecolor=SURFACE)
    for ax, sc in zip(axs, scenarios):
        th = traces[("threshold", sc, seed)]
        st = traces[("static_p95", sc, seed)]
        ax.plot(th["hour"], th["demand"], color=DEMAND, lw=1.2, label="demand")
        for name, tr in (("threshold", th), ("static_p95", st)):
            ax.step(tr["hour"], tr["servers"] * cl.server_capacity * cl.sla_util, where="mid",
                    color=POLICY_COLORS[name], lw=1.4, label=f"SLA capacity, {name}")
        ax.set_ylim(0, cl.max_feasible_demand * 1.05)
        ax.set_ylabel(sc, color=INK, fontsize=9)
        _style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    axs[-1].set_xlabel("hour of day", color=MUTED, fontsize=9)
    axs[-1].set_xticks(range(0, 25, 3))
    fig.suptitle(f"Demand vs SLA capacity n·C·ρ: threshold vs static_p95 (eval seed {seed})",
                 fontsize=11, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rollout(tr, env, scenario, seed, path):
    import matplotlib.pyplot as plt

    cl = env.cluster
    h, n = tr["hour"].to_numpy(), tr["servers"].to_numpy()
    blue = POLICY_COLORS["threshold"]
    fig, axs = plt.subplots(4, 1, figsize=(9, 9), sharex=True, facecolor=SURFACE)
    fig.suptitle(f"Threshold baseline rollout — {scenario}, eval seed {seed}", fontsize=11, color=INK,
                 x=0.02, ha="left")
    ax = axs[0]
    ax.plot(h, tr["demand"], color=DEMAND, lw=1.3, label="demand")
    ax.step(h, n * cl.server_capacity * cl.sla_util, where="mid", color=blue, lw=1.5, label="SLA capacity n·C·ρ")
    ax.set_ylabel("req/s", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax = axs[1]
    ax.plot(h, np.minimum(tr["cpu_util"], 1.6), color=blue, lw=1.2)
    for y, lab, ls, va in ((cl.sla_util, f"SLA {cl.sla_util:.2f}", "--", "bottom"),
                           (0.75, "scale-up 0.75", ":", "top"), (0.35, "scale-down 0.35", ":", "bottom"),
                           (env.sim_cfg.over_util, "over-prov. 0.30", "-.", "top")):
        ax.axhline(y, color=MUTED, ls=ls, lw=0.9)
        ax.text(24.2, y, lab, va=va, fontsize=7, color=MUTED)
    ax.set_ylabel("CPU utilisation\n(load, clipped 1.6)", color=MUTED, fontsize=9)
    ax = axs[2]
    ax.step(h, n, where="mid", color=INK, lw=1.3)
    up, dn = tr["action"].to_numpy() == ACTION_UP, tr["action"].to_numpy() == ACTION_DOWN
    ax.scatter(h[up], n[up], marker="^", s=24, color="#1baf7a", label="scale up", zorder=3, edgecolor="white", lw=0.6)
    ax.scatter(h[dn], n[dn], marker="v", s=24, color="#eb6834", label="scale down", zorder=3, edgecolor="white", lw=0.6)
    ax.set_ylabel("servers", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax = axs[3]
    ax.plot(h, tr["reward"].cumsum(), color=blue, lw=1.5)
    ax.set_ylabel("cumulative reward\n(balanced)", color=MUTED, fontsize=9)
    ax.set_xlabel("hour of day", color=MUTED, fontsize=9)
    ax.set_xticks(range(0, 25, 3))
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--seeds", type=int, default=None, help="eval seeds per scenario (default: config)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    env = env_from_config(cfg)
    scenarios = list(cfg.evaluation.scenarios)
    seeds = eval_seeds(args.seeds) if args.seeds else cfg.evaluation.seeds
    pols = make_baselines(cfg)
    first = seeds[0]

    t0 = time.perf_counter()
    res = evaluate_many(pols, env, scenarios, seeds, presets=cfg.reward.presets,
                        keep_traces=[(s, first) for s in scenarios],
                        trace_dir=ROOT / "results/traces/baselines")
    dt = time.perf_counter() - t0
    ep = res.episodes
    summ = summarize(ep)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    ep.to_csv(ROOT / "results/tables/baselines_episodes.csv", index=False)
    summ.to_csv(ROOT / "results/tables/baselines_summary.csv", index=False)

    print(f"Evaluated {len(pols)} policies x {len(scenarios)} scenarios x {len(seeds)} eval seeds "
          f"({seeds[0]}..{seeds[-1]}) = {len(ep)} episodes in {dt:.1f} s; env preset: {cfg.env.reward_preset}\n")
    print("Static sizes (training seeds 0..%d): %s\n" % (cfg.baselines.static_fit_seeds - 1,
          {k: v.sizes for k, v in pols.items() if hasattr(v, "sizes")}))

    order = {p: i for i, p in enumerate(pols)}
    sorder = {s: i for i, s in enumerate(scenarios + ["all"])}
    summ = summ.sort_values(by=["scenario", "policy"], key=lambda c: c.map(sorder) if c.name == "scenario"
                            else c.map(order)).reset_index(drop=True)

    e = pd.DataFrame({"scenario": summ["scenario"], "policy": summ["policy"],
                      "SLA %": fmt_ms(summ, "sla_pct", 1), "dropped %": fmt_ms(summ, "dropped_pct", 2),
                      "mean servers": fmt_ms(summ, "mean_servers", 2), "mean CPU": fmt_ms(summ, "mean_cpu_util", 2),
                      "p95 CPU": fmt_ms(summ, "p95_cpu_util", 2),
                      "scaling actions": fmt_ms(summ, "scaling_actions", 1),
                      "over %": fmt_ms(summ, "over_pct", 1), "under %": fmt_ms(summ, "under_pct", 1),
                      "excess srv": fmt_ms(summ, "mean_excess_servers", 2),
                      "shortfall srv": fmt_ms(summ, "mean_shortfall_servers", 2)})
    print(f"## E. Baseline metrics on eval seeds (mean ± std over {len(seeds)} episodes per row)\n")
    print(md_table(e))

    f = pd.DataFrame({"scenario": summ["scenario"], "policy": summ["policy"],
                      **{f"R {k}": fmt_ms(summ, f"return_{k}", 1) for k in cfg.reward.presets},
                      "cost (server-steps)": fmt_ms(summ, "cost", 0)})
    print("## F. Episode return under each reward preset (mean ± std)\n")
    print(md_table(f))

    rank = summ[summ.scenario != "all"].copy()
    rows = []
    for k in cfg.reward.presets:
        best = rank.loc[rank.groupby("scenario", sort=False)[f"return_{k}_mean"].idxmax()]
        rows.append([k] + [best[best.scenario == s]["policy"].iloc[0] for s in scenarios])
    print("## G. Best baseline by mean return, per preset and scenario\n")
    print(md_table(pd.DataFrame(rows, columns=["preset"] + scenarios)))

    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        figs = ROOT / "results/figures"
        figs.mkdir(parents=True, exist_ok=True)
        plot_metrics(summ, list(pols), scenarios, figs / "baselines_metrics.png")
        plot_tradeoff(summ, scenarios, figs / "baselines_tradeoff.png")
        plot_capacity(res.traces, env, scenarios, first, figs / "baselines_capacity.png")
        if "spike" in scenarios:
            plot_rollout(res.traces[("threshold", "spike", first)], env, "spike", first,
                         figs / "baseline_rollout_spike.png")
        print("Saved figures to results/figures/: baselines_metrics.png, baselines_tradeoff.png, "
              "baselines_capacity.png, baseline_rollout_spike.png")


if __name__ == "__main__":
    main()
