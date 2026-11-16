"""Module 3 sanity / calibration check for the simulator and reward presets.

Runs four simple reference allocations through simulate_step + compute_reward on each
workload scenario. These are NOT the Module 5 baselines; they only check that the
simulator behaves as designed and that no preset makes a degenerate policy optimal.

  oracle      clairvoyant: n_t = required(d_t), any jump size (lower bound on cost, 0 SLA)
  lag1        perfect but one step late: n_t = required(d_{t-1}), any jump size
  track_pm1   one step late AND limited to +/-1 server per step (the agent's action set)
  static_max  always max_servers

Usage:  python scripts/check_simulator.py [--seeds 5] [--days 1] [--config PATH]
"""

from __future__ import annotations

import argparse

import numpy as np

from autoscale_rl.config import ClusterConfig
from autoscale_rl.reward import compute_reward, load_reward_presets
from autoscale_rl.simulator import (
    ACTION_DOWN, ACTION_HOLD, ACTION_UP, apply_action, load_simulator_config,
    required_servers, simulate_step,
)
from autoscale_rl.workloads import SCENARIOS, generate_workload

POLICIES = ("oracle", "lag1", "track_pm1", "static_max")


def allocations(policy: str, demand: np.ndarray, cluster: ClusterConfig) -> list[int]:
    req = [required_servers(d, cluster) for d in demand]
    if policy == "oracle":
        return req
    if policy == "static_max":
        return [cluster.max_servers] * len(demand)
    if policy == "lag1":
        return [req[0]] + req[:-1]
    if policy == "track_pm1":
        n = [req[0]]
        for t in range(1, len(demand)):
            a = ACTION_UP if req[t - 1] > n[-1] else ACTION_DOWN if req[t - 1] < n[-1] else ACTION_HOLD
            n.append(apply_action(n[-1], a, cluster))
        return n
    raise ValueError(policy)


def implied_action(prev: int, cur: int) -> int:
    return ACTION_UP if cur > prev else ACTION_DOWN if cur < prev else ACTION_HOLD


def run(policy, demand, cluster, sim, presets):
    n = allocations(policy, demand, cluster)
    stats = {"sla": 0, "drop%": 0.0, "over": 0, "mean_n": float(np.mean(n)),
             "changes": int(sum(a != b for a, b in zip(n, n[1:])))}
    rewards = {k: 0.0 for k in presets}
    dropped = 0.0
    for t, d in enumerate(demand):
        o = simulate_step(n[t], d, cluster, sim)
        stats["sla"] += o.sla_violation
        stats["over"] += o.over_provisioned
        dropped += o.dropped
        a = ACTION_HOLD if t == 0 else implied_action(n[t - 1], n[t])
        for k, cfg in presets.items():
            rewards[k] += compute_reward(o, a, cfg)[0]
    stats["drop%"] = 100.0 * dropped / max(float(np.sum(demand)), 1e-12)
    return stats, rewards


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5, help="seeds 0..N-1 averaged")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--config", default=None, help="project YAML (default: configs/default.yaml)")
    args = ap.parse_args()

    cluster = ClusterConfig()
    sim = load_simulator_config(args.config)
    presets, _ = load_reward_presets(args.config)
    length = 288 * args.days

    cols = ["sla", "drop%", "over", "mean_n", "changes"] + [f"R:{k}" for k in presets]
    print(f"Mean per episode over seeds 0..{args.seeds - 1}, {length} steps "
          f"(R = episode reward per preset)")
    print(f"{'scenario':<9}{'policy':<12}" + "".join(f"{c:>15}" for c in cols))
    for sc in SCENARIOS:
        for pol in POLICIES:
            acc = []
            for seed in range(args.seeds):
                st, rw = run(pol, generate_workload(sc, length, seed), cluster, sim, presets)
                acc.append([st["sla"], st["drop%"], st["over"], st["mean_n"], st["changes"]]
                           + [rw[k] for k in presets])
            m = np.mean(acc, axis=0)
            print(f"{sc:<9}{pol:<12}" + "".join(f"{v:>15.2f}" for v in m))
        print()


if __name__ == "__main__":
    main()
