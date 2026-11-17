"""Module 6: choose the Q-Learning discount factor gamma on VALIDATION traces only.

For each gamma and each training seed, train with the config's other settings and record the
greedy return on the validation traces (``training.val_seeds``: 2**30 + 2**20 + i, disjoint from
training seeds and from the test seeds used for every reported result). The chosen gamma is the
one with the highest mean final validation return; the test traces are never touched here.

Output: results/tables/q_learning_gamma_sweep.csv and a Markdown table on stdout.
Usage:  python scripts/tune_q_learning.py [--gammas 0.9 0.95 0.99] [--episodes N] [--jobs 2]
Original implementation.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autoscale_rl.agents import QLearningAgent  # noqa: E402
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.env import env_from_config  # noqa: E402
from autoscale_rl.training import train  # noqa: E402


def run_one(config_path: str, gamma: float, seed: int, n_episodes: int) -> dict:
    cfg = load_config(config_path)
    env = env_from_config(cfg)
    qcfg = dataclasses.replace(cfg.q_learning, gamma=gamma)
    agent = QLearningAgent.for_env(env, qcfg, seed=seed)
    res = train(agent, env, n_episodes, seed, eval_every=cfg.training.eval_every,
                val_seeds=cfg.training.val_seeds, val_scenarios=cfg.evaluation.scenarios)
    v = res.validation[res.validation.scenario == "all"].set_index("episode")
    last = v.iloc[-1]
    tail = v.iloc[-5:]  # last 5 validation points (smoother than the final one alone)
    return {"gamma": gamma, "train_seed": seed, "episodes": n_episodes,
            "val_return_final": last["return_env_mean"], "val_return_last5": tail["return_env_mean"].mean(),
            "val_sla_pct_final": last["sla_pct_mean"], "val_mean_servers_final": last["mean_servers_mean"],
            "seconds": res.seconds}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    ap.add_argument("--episodes", type=int, default=None, help="default: q_learning.n_episodes")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: training.seeds")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    n_eps = a.episodes or cfg.q_learning.n_episodes
    seeds = a.seeds or list(cfg.training.seeds)
    jobs = [(a.config, g, s, n_eps) for g in a.gammas for s in seeds]
    t0 = time.perf_counter()
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(run_one, *zip(*jobs)))
    else:
        rows = [run_one(*j) for j in jobs]
    df = pd.DataFrame(rows)
    out = Path(a.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "q_learning_gamma_sweep.csv", index=False)
    g = df.groupby("gamma")
    s = pd.DataFrame({
        "final R (mean ± std)": g.val_return_final.agg(lambda x: f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"),
        "last-5 R": g.val_return_last5.mean().map("{:.1f}".format),
        "SLA %": g.val_sla_pct_final.mean().map("{:.2f}".format),
        "mean servers": g.val_mean_servers_final.mean().map("{:.2f}".format),
    })
    best = g.val_return_final.mean().idxmax()
    print(f"gamma sweep: {n_eps} episodes x seeds {seeds}; validation seeds {cfg.training.val_seeds}; "
          f"{time.perf_counter() - t0:.0f} s wall\n")
    print("| gamma | " + " | ".join(s.columns) + " |\n|---|" + "---|" * len(s.columns))
    for gm, r in s.iterrows():
        print(f"| {gm:g}{' (chosen)' if gm == best else ''} | " + " | ".join(r) + " |")
    print(f"\nhighest mean final validation return: gamma = {best:g}")


if __name__ == "__main__":
    main()
