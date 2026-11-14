"""Plot one example trace per scenario and print summary statistics.

Usage (from the project root):
    python scripts/plot_workloads.py
    python scripts/plot_workloads.py --config configs/default.yaml --seed 3 --days 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np

from autoscale_rl.config import load_config
from autoscale_rl.workloads import SCENARIOS, describe_workload, generate_workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--days", type=int, default=1, help="trace length in simulated days")
    parser.add_argument("--out", default="results/figures/workloads.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    length = args.days * cfg.workload.steps_per_day
    hours = np.arange(length) * cfg.workload.step_minutes / 60.0
    ceiling = cfg.cluster.max_feasible_demand

    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(10, 11), sharex=True, sharey=True)
    print(f"{'scenario':<9} {'mean':>8} {'max':>8} {'peak/med':>9} {'max jump':>9} {'servers@peak':>13}")
    for ax, name in zip(axes, SCENARIOS):
        demand = generate_workload(name, length, args.seed, cluster=cfg.cluster, workload=cfg.workload)
        s = describe_workload(demand, cfg.cluster)
        print(
            f"{name:<9} {s['mean']:8.1f} {s['max']:8.1f} {s['peak_to_median']:9.2f}"
            f" {s['max_step_change']:9.1f} {int(s['servers_needed_at_peak']):13d}"
        )
        ax.plot(hours, demand, color="#2563eb", linewidth=1.2)
        ax.axhline(ceiling, color="#dc2626", linestyle="--", linewidth=0.9)
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("req/s")
        ax.grid(alpha=0.3)
    axes[0].text(
        0.995, 0.93, "max servable without SLA violation", transform=axes[0].transAxes,
        ha="right", va="top", fontsize=8, color="#dc2626",
    )
    axes[-1].set_xlabel("simulated time (hours)")
    fig.suptitle(f"Workload scenarios (seed {args.seed}, {cfg.workload.step_minutes}-min steps)")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
