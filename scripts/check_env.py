"""Module 4 environment check: API compliance, reference rollouts, discretiser coverage, speed.

Runs three simple *reference controllers* through CloudAutoscalingEnv. They are NOT the Module 5
baselines (the CPU-threshold and static baselines are built there); they only show that the
environment behaves as designed and give Module 6 a feel for the state space.

  random   uniform random action
  hold     never scales (keeps n_0 = required(d_0) all day)
  track    one server per step towards required(d_t), using only the observation

Outputs (paths relative to the repo):
  stdout                                   tables A-D (markdown)
  results/tables/env_check_reference.csv   table A
  results/tables/env_check_states.csv      table B
  results/figures/env_rollout_<scenario>.png   4-panel rollout of `track` on one eval trace
  results/figures/env_rollouts_all.png     demand vs capacity, all scenarios, `track`

Usage: python scripts/check_env.py [--seeds 5] [--scenario peak] [--no-plots]
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np

from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig
from autoscale_rl.observation import TREND_NAMES, Discretizer
from autoscale_rl.reward import REWARD_PRESETS
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, required_servers
from autoscale_rl.workloads import SCENARIOS, eval_seeds

ROOT = Path(__file__).resolve().parent.parent
UTIL_BIN_NAMES = ("<=0.30", "0.30-0.50", "0.50-0.70", "0.70-0.85", "0.85-1.00", ">1.00")
CONTROLLERS = ("random", "hold", "track")

# Reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6a64", "#e4e3de"


def make_policy(name: str, env: CloudAutoscalingEnv, rng: np.random.Generator):
    cl = env.cluster

    def track(obs):
        d = float(obs[2]) * cl.max_feasible_demand
        n = int(round(float(obs[1]) * cl.max_servers))
        target = required_servers(d, cl)
        return ACTION_UP if target > n else ACTION_DOWN if target < n else ACTION_HOLD

    return {"random": lambda o: int(rng.integers(3)), "hold": lambda o: ACTION_HOLD, "track": track}[name]


def run_episode(env, policy, options):
    obs, info = env.reset(options=options)
    rec = {"t": [0], "demand": [info["demand"]], "servers": [info["servers"]],
           "util": [info["outcome"]["cpu_util"]], "action": [None], "reward": [0.0], "obs": [obs]}
    infos = []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        infos.append(info)
        rec["t"].append(info["t"]); rec["demand"].append(info["demand"])
        rec["servers"].append(info["servers"]); rec["util"].append(info["outcome"]["cpu_util"])
        rec["action"].append(info["action"]); rec["reward"].append(r); rec["obs"].append(obs)
    return rec, infos


def episode_stats(infos):
    o = [i["outcome"] for i in infos]
    dropped, demand = sum(x["dropped"] for x in o), sum(x["demand"] for x in o)
    return {
        "sla": sum(x["sla_violation"] for x in o),
        "drop%": 100.0 * dropped / max(demand, 1e-12),
        "over": sum(x["over_provisioned"] for x in o),
        "mean_n": float(np.mean([x["servers"] for x in o])),
        "changes": sum(i["scaled"] for i in infos),
    }


def preset_returns(infos, rewards_by_preset):
    # Recompute each preset's return from the logged outcomes (dynamics don't depend on the preset).
    from autoscale_rl.reward import compute_reward
    from autoscale_rl.simulator import StepOutcome
    out = {}
    for name, cfg in rewards_by_preset.items():
        out[name] = sum(compute_reward(StepOutcome(**i["outcome"]), i["action"], cfg)[0] for i in infos)
    return out


def md_table(header, rows, fmt="{:.2f}"):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |\n"
    return s


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


# ------------------------------------------------------------------ plots
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rollout(rec, env, scenario, seed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cl, wl = env.cluster, env.workload
    h = np.array(rec["t"]) * wl.step_minutes / 60.0
    n = np.array(rec["servers"])
    fig, axs = plt.subplots(4, 1, figsize=(9, 9), sharex=True, facecolor="#fcfcfb")
    fig.suptitle(f"Environment rollout — reference 'track' controller, {scenario}, eval seed {seed}",
                 fontsize=11, color=INK, x=0.02, ha="left")

    ax = axs[0]
    ax.plot(h, rec["demand"], color=BLUE, lw=1.6, label="demand d_t")
    ax.step(h, n * cl.server_capacity * cl.sla_util, where="post", color=ORANGE, lw=1.6,
            label="SLA capacity n_t·C·ρ")
    ax.set_ylabel("req/s", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    ax = axs[1]
    ax.plot(h, rec["util"], color=BLUE, lw=1.4)
    ax.axhline(cl.sla_util, color=MUTED, ls="--", lw=1)
    ax.axhline(env.sim_cfg.over_util, color=MUTED, ls=":", lw=1)
    ax.text(0.2, cl.sla_util, f"SLA threshold {cl.sla_util:.2f}", va="bottom", fontsize=7, color=MUTED)
    ax.text(0.2, env.sim_cfg.over_util, f"over-provisioning threshold {env.sim_cfg.over_util:.2f}",
            va="bottom", fontsize=7, color=MUTED)
    ax.set_ylabel("CPU utilisation", color=MUTED, fontsize=9)

    ax = axs[2]
    ax.step(h, n, where="post", color=INK, lw=1.4)
    acts = np.array([a if a is not None else ACTION_HOLD for a in rec["action"]])
    up, dn = acts == ACTION_UP, acts == ACTION_DOWN
    ax.scatter(h[up], n[up], marker="^", s=22, color=AQUA, label="scale up", zorder=3, edgecolor="white", lw=0.6)
    ax.scatter(h[dn], n[dn], marker="v", s=22, color=ORANGE, label="scale down", zorder=3, edgecolor="white", lw=0.6)
    ax.set_ylabel("servers", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    ax = axs[3]
    ax.plot(h, np.cumsum(rec["reward"]), color=BLUE, lw=1.6)
    ax.set_ylabel("cumulative reward\n(balanced)", color=MUTED, fontsize=9)
    ax.set_xlabel("hour of day", color=MUTED, fontsize=9)
    ax.set_xticks(range(0, 25, 3))
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all(recs, env, seed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cl, wl = env.cluster, env.workload
    fig, axs = plt.subplots(len(recs), 1, figsize=(9, 2.0 * len(recs)), sharex=True, facecolor="#fcfcfb")
    fig.suptitle(f"Demand vs SLA capacity under the 'track' controller (eval seed {seed})",
                 fontsize=11, color=INK, x=0.02, ha="left")
    for ax, (sc, rec) in zip(axs, recs.items()):
        h = np.array(rec["t"]) * wl.step_minutes / 60.0
        ax.plot(h, rec["demand"], color=BLUE, lw=1.3, label="demand")
        ax.step(h, np.array(rec["servers"]) * cl.server_capacity * cl.sla_util, where="post",
                color=ORANGE, lw=1.3, label="SLA capacity")
        ax.set_ylim(0, cl.max_feasible_demand * 1.05)
        ax.set_ylabel(sc, color=INK, fontsize=9)
        _style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    axs[-1].set_xlabel("hour of day", color=MUTED, fontsize=9)
    axs[-1].set_xticks(range(0, 25, 3))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5, help="workload seeds 0..N-1 for tables A/B")
    ap.add_argument("--scenario", default="peak", help="scenario for the 4-panel rollout figure")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    # D. API compliance
    from gymnasium.utils.env_checker import check_env
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(CloudAutoscalingEnv(), skip_render_check=True)
    print(f"## D. gymnasium check_env: passed ({len(caught)} warnings)\n")

    env = CloudAutoscalingEnv(EnvConfig())
    disc = Discretizer(env.cluster, env.obs_cfg)
    rng = np.random.default_rng(0)

    # A. reference controllers, B. discretiser coverage
    rows_a, util_counts, trend_counts, states = [], {}, {}, {}
    for sc in SCENARIOS:
        for ctrl in CONTROLLERS:
            acc = []
            for seed in range(args.seeds):
                rec, infos = run_episode(env, make_policy(ctrl, env, rng), {"scenario": sc, "workload_seed": seed})
                st = episode_stats(infos)
                ret = preset_returns(infos, REWARD_PRESETS)
                acc.append([st["sla"], st["drop%"], st["over"], st["mean_n"], st["changes"]] + list(ret.values()))
                for obs in rec["obs"][:-1]:          # observations the agent acts on
                    u, ni, tr, tb = disc.to_tuple(obs)
                    util_counts.setdefault(ctrl, np.zeros(6))[u] += 1
                    trend_counts.setdefault(ctrl, np.zeros(3))[tr] += 1
                    states.setdefault(ctrl, set()).add(disc(obs))
            rows_a.append([sc, ctrl] + [float(v) for v in np.mean(acc, axis=0)])
    head_a = ["scenario", "controller", "SLA steps", "drop %", "over steps", "mean servers",
              "scaling changes"] + [f"R {k}" for k in REWARD_PRESETS]
    print(f"## A. Reference controllers, mean per episode (288 decisions), workload seeds 0..{args.seeds - 1}\n")
    print(md_table(head_a, rows_a))
    write_csv(ROOT / "results/tables/env_check_reference.csv", head_a, rows_a)

    head_b = ["controller"] + [f"util {b}" for b in UTIL_BIN_NAMES] + [f"trend {t}" for t in TREND_NAMES] \
        + [f"states visited (of {disc.n_states})"]
    rows_b = []
    for ctrl in CONTROLLERS:
        u = 100 * util_counts[ctrl] / util_counts[ctrl].sum()
        t = 100 * trend_counts[ctrl] / trend_counts[ctrl].sum()
        rows_b.append([ctrl] + [float(x) for x in u] + [float(x) for x in t] + [len(states[ctrl])])
    print("## B. Discretiser coverage (% of decision steps, all scenarios pooled)\n")
    print(md_table(head_b, rows_b, fmt="{:.1f}"))
    write_csv(ROOT / "results/tables/env_check_states.csv", head_b, rows_b)

    # C. speed
    pol = make_policy("random", env, rng)
    t0, steps = time.perf_counter(), 0
    for k in range(20):
        obs, _ = env.reset(seed=k)
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(pol(obs)); steps += 1; done = term or trunc
    dt = time.perf_counter() - t0
    print(f"## C. Speed: {steps} steps in {dt:.2f} s = {steps / dt:,.0f} steps/s "
          f"({dt / 20 * 1000:.0f} ms per 288-step episode, random actions, includes trace generation)\n")

    if not args.no_plots:
        seed = eval_seeds(1)[0]
        track = make_policy("track", env, rng)
        recs = {sc: run_episode(env, track, {"scenario": sc, "workload_seed": seed})[0] for sc in SCENARIOS}
        p1 = ROOT / f"results/figures/env_rollout_{args.scenario}.png"
        plot_rollout(recs[args.scenario], env, args.scenario, seed, p1)
        p2 = ROOT / "results/figures/env_rollouts_all.png"
        plot_all(recs, env, seed, p2)
        print(f"Saved {p1.relative_to(ROOT)} and {p2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
