"""Module 7: choose the DQN learning rate and discount factor on VALIDATION traces only.

Grid: lr x gamma (default 3e-4, 1e-3 x 0.90, 0.95), every training seed, other settings from the
``dqn:`` config section. Selection rule (same as the Module 6 gamma sweep): the setting with the
highest mean final greedy validation return over training seeds. Validation traces are
``training.val_seeds`` (2**30 + 2**20 + i); the test traces are never touched here.

Output: results/tables/dqn_sweep.csv and a Markdown table on stdout.
Usage:  python scripts/tune_dqn.py [--lrs 0.0003 0.001] [--gammas 0.9 0.95] [--episodes N] [--jobs 4]
Original implementation (structure mirrors scripts/tune_q_learning.py).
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

from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.env import env_from_config  # noqa: E402
from autoscale_rl.training import train  # noqa: E402


def run_one(config_path: str, lr: float, gamma: float, seed: int, n_episodes: int) -> dict:
    import torch
    torch.set_num_threads(1)                      # one process per run; avoids thread oversubscription
    from autoscale_rl.agents import DQNAgent
    cfg = load_config(config_path)
    env = env_from_config(cfg)
    dcfg = dataclasses.replace(cfg.dqn, lr=lr, gamma=gamma, n_episodes=n_episodes)
    agent = DQNAgent.for_env(env, dcfg, seed=seed)
    res = train(agent, env, n_episodes, seed, eval_every=cfg.training.eval_every,
                val_seeds=cfg.training.val_seeds, val_scenarios=cfg.evaluation.scenarios)
    v = res.validation[res.validation.scenario == "all"].set_index("episode")
    last, tail = v.iloc[-1], v.iloc[-5:]
    return {"lr": lr, "gamma": gamma, "train_seed": seed, "episodes": n_episodes,
            "val_return_final": last["return_env_mean"], "val_return_last5": tail["return_env_mean"].mean(),
            "val_return_best": v["return_env_mean"].max(), "val_sla_pct_final": last["sla_pct_mean"],
            "val_mean_servers_final": last["mean_servers_mean"],
            "val_scaling_actions_final": last["scaling_actions_mean"], "seconds": res.seconds}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.90, 0.95])
    ap.add_argument("--episodes", type=int, default=None, help="default: dqn.n_episodes")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: training.seeds")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    n_eps = a.episodes or cfg.dqn.n_episodes
    seeds = a.seeds or list(cfg.training.seeds)
    jobs = [(a.config, lr, g, s, n_eps) for lr in a.lrs for g in a.gammas for s in seeds]
    t0 = time.perf_counter()
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(run_one, *zip(*jobs)))
    else:
        rows = [run_one(*j) for j in jobs]
    df = pd.DataFrame(rows)
    out = Path(a.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dqn_sweep.csv", index=False)
    g = df.groupby(["lr", "gamma"])
    s = pd.DataFrame({
        "final R (mean ± std)": g.val_return_final.agg(lambda x: f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"),
        "last-5 R": g.val_return_last5.mean().map("{:.1f}".format),
        "SLA %": g.val_sla_pct_final.mean().map("{:.2f}".format),
        "mean servers": g.val_mean_servers_final.mean().map("{:.2f}".format),
        "scaling actions": g.val_scaling_actions_final.mean().map("{:.1f}".format),
        "s per run": g.seconds.mean().map("{:.0f}".format),
    })
    best = g.val_return_final.mean().idxmax()
    print(f"DQN sweep: {n_eps} episodes x seeds {seeds}; validation seeds {cfg.training.val_seeds}; "
          f"{time.perf_counter() - t0:.0f} s wall\n")
    print("| lr | gamma | " + " | ".join(s.columns) + " |\n|---|---|" + "---|" * len(s.columns))
    for (lr, gm), r in s.iterrows():
        mark = " (chosen)" if (lr, gm) == best else ""
        print(f"| {lr:g} | {gm:g}{mark} | " + " | ".join(r) + " |")
    print(f"\nhighest mean final validation return: lr = {best[0]:g}, gamma = {best[1]:g}")


if __name__ == "__main__":
    main()
