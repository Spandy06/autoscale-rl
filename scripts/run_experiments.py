"""Module 8: run registry experiments (train every seed, save, evaluate on test traces) and the baselines.

Usage:
  python scripts/run_experiments.py                       # every entry of configs/experiments.yaml
  python scripts/run_experiments.py --only dqn_balanced_no_spike q_learning_balanced_no_spike
  python scripts/run_experiments.py --list
  python scripts/run_experiments.py --jobs 4 --force      # --force: overwrite an id whose spec/config changed
  python scripts/run_experiments.py --config configs/extras.yaml --registry configs/experiments_extras.yaml --no-baselines
                                                          # Module 12 extras (keeps _baselines/ untouched)

Results go to results/experiments/<id>/ (see autoscale_rl/experiments.py). Finished (experiment, seed)
runs are kept, so an interrupted run resumes. Then run scripts/report_unseen.py for the tables and figures.
Original implementation.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.experiments import (DEFAULT_REGISTRY, DEFAULT_ROOT, fingerprint_status, is_done, load_registry,  # noqa: E402
                                      run_experiments, select)
from autoscale_rl.reward_study import check_preset_consistency  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--only", nargs="+", default=None, help="experiment ids (default: all)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--force", action="store_true", help="overwrite experiments whose spec or config changed")
    ap.add_argument("--list", action="store_true", help="show the registry and progress, then exit")
    ap.add_argument("--no-baselines", action="store_true",
                    help="do not re-run the baselines (results/experiments/_baselines is left as it is)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    check_preset_consistency(cfg)          # YAML presets = code presets (Module 9 guard; Module 12 extras allowed)
    registry = load_registry(a.registry)
    specs = select(registry, a.only)
    if a.list:
        for s in specs:
            r = s.resolve(cfg)
            done = sum(is_done(a.root, r.id, k) for k in r.seeds)
            print(f"{r.id:34s} {r.agent:10s} preset={r.preset:12s} held_out={list(r.exclude_scenarios)!s:10s} "
                  f"episodes={r.episodes:5d} seeds={list(r.seeds)} done={done}/{len(r.seeds)} "
                  f"spec={fingerprint_status(r, cfg, a.root)}")
        return
    t0 = time.perf_counter()
    print(f"{len(specs)} experiment(s), {a.jobs} job(s) -> {a.root}")
    # baselines for every hold-out in the registry, so --only never drops a plan another report needs
    holdouts = [s.exclude_scenarios for s in registry.values()]
    rep = run_experiments(specs, cfg, a.root, jobs=a.jobs, force=a.force, baseline_holdouts=holdouts,
                          baselines=not a.no_baselines)
    print(f"trained {len(rep.trained)} (experiment, seed) runs in {rep.seconds:.0f} s; "
          f"kept {len(rep.skipped)}; total {time.perf_counter() - t0:.0f} s wall")
    for exp_id, res in rep.results.items():
        s = res["summary"].query("scenario == 'all'").iloc[0]
        print(f"  {exp_id:34s} R own {s.return_env_mean:8.1f} ± {s.return_env_std:4.1f}  "
              f"R balanced {s.return_balanced_mean:8.1f} ± {s.return_balanced_std:4.1f}  "
              f"SLA {s.sla_pct_mean:5.2f} %  servers {s.mean_servers_mean:5.2f}  "
              f"scaling {s.scaling_actions_mean:6.1f}/day")


if __name__ == "__main__":
    main()
