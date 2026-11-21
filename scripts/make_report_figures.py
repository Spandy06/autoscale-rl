"""Module 10: final report figures and consolidated results, regenerated from results/ (no training).

Reads the Module 8 runner output (results/experiments/: every registry experiment and the baselines on the
same 50 test traces) and the Module 5-9 tables (results/tables/, for the consistency check only). Agents are
never loaded; nothing is trained. The workload figure is regenerated from the generator, and the baselines are
re-run on the validation traces for the learning-curve reference lines (deterministic, a few seconds).

Outputs (under --out, default results/report/):
  figures/fig01_workloads.png ... fig09_reward_curves.png   report figures, one style, numbered
  captions.md                     figure list: number, file, caption, data, earlier-module figure
  report_tables.md                Tables 1-8 (report) and A1-A3 (appendix), Markdown
  tables/*.csv                    the same tables as CSV (consolidated.csv = Tables 2-3)
  tables/claims_check.csv         every number quoted in the feature reports, re-derived (Table A3)
  tables/consistency.csv          regenerated vs the Module 5-9 tables (Table A2)
  Module 12 extras (only when configs/experiments_extras.yaml has finished experiments; skipped otherwise):
  figures/fig10_extras.png        cost-leaning lambda path and change-penalty study
  tables/extras_*.csv             Tables 9-10, A4 (extras per seed), A5 (rescoring check)

Every reported number is on the test traces (2**30 + i). Exit status 1 if a quoted number or a module table
does not match (rounding ties are reported, not failed).

Usage:  python scripts/make_report_figures.py [--root results/experiments] [--tables results/tables]
                                              [--out results/report] [--no-plots]
                                              [--extras-config configs/extras.yaml]
                                              [--extras-registry configs/experiments_extras.yaml]
Tables 1-8 and A1-A3 and Figures 1-9 never depend on the extras (Module 12 adds Tables 9-10, A4-A5, Figure 10).
Original implementation; figure functions of Modules 6-9 are reused (train_dqn.py, report_unseen.py,
report_reward_study.py).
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

from autoscale_rl import extras as X  # noqa: E402
from autoscale_rl import report as R  # noqa: E402
from autoscale_rl.config import DEFAULT_CONFIG_YAML, load_config  # noqa: E402
from autoscale_rl.evaluation import summarize  # noqa: E402
from autoscale_rl.experiments import DEFAULT_REGISTRY, DEFAULT_ROOT, load_registry, load_results  # noqa: E402
from autoscale_rl.reward_study import (check_preset_consistency, complete_agents, cross_scores,  # noqa: E402
                                       diagonal_check, exchange_rate_table, preset_order, reference_allocations,
                                       study_specs)

SHORT = {"cost_focused": "cost", "balanced": "balanced", "sla_focused": "SLA"}
EXTRAS_CONFIG = ROOT / "configs" / "extras.yaml"
EXTRAS_REGISTRY = ROOT / "configs" / "experiments_extras.yaml"
N_CORE_FIGURES = 9                                                          # Figures 1-9 (Module 10); 10 = extras
LAMBDA_PATH = ("cost_focused", "cost_leaning", "balanced", "sla_focused")   # Table 9 / Figure 10(a) order
N_PER, N_ALL = 10, 50          # test traces per scenario / pooled; set from the config in main()
NAME = {"q_learning": "Q-Learning", "dqn": "DQN"}


def lam(cfg, p):
    return cfg.reward.presets[p].w_sla


def policy_label(pid: str) -> str:
    for p, lab, t in R.AGENT_ROWS:
        if p == pid:
            return f"{lab} ({SHORT[t]})"
    for p, lab, _ in R.BASELINE_ROWS:
        if p == pid:
            return lab
    return pid


# --------------------------------------------------------------------------- tables
def table_setup(cfg) -> str:
    cl, wl, q, d, tr, b, ev = cfg.cluster, cfg.workload, cfg.q_learning, cfg.dqn, cfg.training, cfg.baselines, cfg.evaluation
    o = cfg.env.observation
    n_util = len(o.util_edges) + 1
    ex = exchange_rate_table(cfg)
    w0 = cfg.reward.presets[ex.preset.iloc[0]]
    rows = [
        ["Cluster", f"{cl.min_servers}–{cl.max_servers} identical servers, {cl.server_capacity:g} req/s each; SLA "
                    f"violation when CPU load > {cl.sla_util:g}; over-provisioned when load < {cfg.simulator.over_util:g}"],
        ["Episode", f"one simulated day: {wl.episode_length} decisions of {wl.step_minutes} min; traces capped at "
                    f"{wl.headroom:g} × the largest demand {cl.max_servers} servers can serve within the SLA"],
        ["Scenarios", ", ".join(ev.scenarios)],
        ["Actions", "scale down / hold / scale up (one server per step, instant provisioning)"],
        ["Observation", "CPU load (clipped 2), servers / N_max, demand / D_max, demand change / D_max, time of day (sin, cos)"],
        ["Reward", "−w_cost·n/N_max − w_sla·1[SLA] − w_over·1[over-provisioned] − w_chg·1[scaled] − w_drop·dropped/D_max; "
                   f"w_cost {w0.w_cost:g}, w_over {w0.w_over:g}, w_chg {w0.w_chg:g} in every preset"],
        ["Reward presets", "; ".join(f"{r.preset}: λ = w_sla = w_drop = {r.w_sla:g} (one SLA-violation step = "
                                     f"{r.server_steps_per_sla_step:g} server-steps)" for r in ex.itertuples())],
        ["CPU threshold", f"scale up if load > {b.threshold_up:g}, down if load < {b.threshold_down:g} (not tuned)"],
        ["Static plans", f"{b.static_quantile:.0%} quantile of the required servers on {b.static_fit_seeds} training traces: "
                         "per scenario (knows the label) or pooled over scenarios; static max = 20"],
        ["Q-Learning", f"{n_util} load bins × {cl.max_servers} server counts × 3 trend classes = "
                       f"{n_util * cl.max_servers * 3} states; α {q.alpha:g}, γ {q.gamma:g}, ε {q.epsilon_start:g}→"
                       f"{q.epsilon_end:g} over {q.epsilon_decay_fraction:.0%}, {q.n_episodes} episodes"],
        ["DQN", f"MLP 6–{'–'.join(str(h) for h in d.hidden_sizes)}–3, {d.loss} loss, Adam lr {d.lr:g}, γ {d.gamma:g}, "
                f"batch {d.batch_size}, replay {d.buffer_size:,}, warm-up {d.learning_starts}, update every {d.train_every} "
                f"steps, target copy every {d.target_update_every} updates, grad clip {d.grad_clip:g}, ε {d.epsilon_start:g}→"
                f"{d.epsilon_end:g} over {d.epsilon_decay_fraction:.0%}, {d.n_episodes} episodes"],
        ["Seeds", f"training seeds {list(tr.seeds)} (traces sampled from [0, 2^30)); validation 2^30 + 2^20 + i, "
                  f"{tr.val_seeds_per_scenario} per scenario (learning curves, γ / lr choice); test 2^30 + i, "
                  f"{ev.n_seeds} per scenario = {ev.n_seeds * len(ev.scenarios)} traces (every reported number)"],
    ]
    return ("**Table 1 — Experimental setup** (configs/default.yaml; identical for every experiment except the reward "
            "preset and the held-out scenario; the exchange rate is λ·N_max / w_cost)\n\n" + R.md_table(["component", "setting"], rows))


def table_consolidated(S, presets, n_traces) -> tuple[str, pd.DataFrame]:
    rows, csv = [], []
    ids = [p for p, _, _ in R.AGENT_ROWS + R.BASELINE_ROWS if (p, "all") in S.index]
    best = {p: max(ids, key=lambda i: S.loc[(i, "all"), f"return_{p}_mean"]) for p in presets}
    cols = [("sla_pct", 2), ("dropped_pct", 2), ("mean_servers", 2), ("scaling_actions", 1), ("reversal_pct", 0)]
    for pid, lab, t in R.AGENT_ROWS + R.BASELINE_ROWS:
        if (pid, "all") not in S.index:
            continue
        r = S.loc[(pid, "all")]
        cells = []
        for p in presets:
            c = R.fmt(r[f"return_{p}_mean"], r[f"return_{p}_std"], 1)
            cells.append(f"**{c}**" if (t == p) else c)
            if best[p] == pid:
                cells[-1] += " ★"
        rows.append([lab, t] + cells + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in cols])
        csv.append({"policy": pid, "label": lab, "trained_under": t,
                    **{c: r[c] for c in r.index if c.endswith(("_mean", "_std"))}})
    md = ("**Table 2 — Consolidated results: every policy on the same test traces** (all 5 scenarios pooled, "
          f"{n_traces} traces; agents: mean ± std over 3 training seeds, each seed averaged over the traces; baselines: "
          "mean ± std over traces. Returns under the three presets come from the same rollouts; compare within a column. "
          "**Bold** = the preset the agent was trained under; ★ = best policy in the column. SLA % = share of 5-minute "
          "steps with CPU load above 0.85; undone % = scaling actions reversed on the next step.)\n\n"
          + R.md_table(["policy", "trained under"] + [f"R {p}" for p in presets]
                       + ["SLA %", "dropped %", "mean servers", "scaling actions/day", "undone next step %"], rows))
    return md, pd.DataFrame(csv)


def table_resources(S) -> str:
    """The proposal's resource metrics (E9) for the same policies as Table 2, pooled."""
    cols = [("mean_cpu_util", "mean CPU load", 2), ("over_pct", "over-provisioned steps %", 1),
            ("under_pct", "under-provisioned steps %", 1), ("mean_excess_servers", "excess servers", 2),
            ("mean_shortfall_servers", "shortfall servers", 2), ("cost", "cost (server-steps/day)", 0)]
    rows = []
    for pid, lab, t in R.AGENT_ROWS + R.BASELINE_ROWS:
        if (pid, "all") not in S.index:
            continue
        r = S.loc[(pid, "all")]
        rows.append([lab, t] + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, _, d in cols])
    return (f"**Table 3 — Resource use of every policy** (same {N_ALL} test traces and protocol as Table 2. CPU load = served "
            "load / capacity, capped at 1; over-provisioned = load < 0.30 above the minimum cluster; under-provisioned = "
            "demand dropped; excess / shortfall = servers above / below the smallest violation-free allocation; cost = "
            "server-steps per day at a notional price of 1)\n\n"
            + R.md_table(["policy", "trained under"] + [lab for _, lab, _ in cols], rows))


def table_per_scenario(S, scen) -> tuple[str, pd.DataFrame]:
    pols = ["dqn_balanced", "q_learning_balanced", "threshold", "static_p95", "static_p95_pooled"]
    pols = [p for p in pols if (p, "all") in S.index]
    best = {sc: max(pols, key=lambda p: S.loc[(p, sc), "return_balanced_mean"]) for sc in scen + ["all"]}
    rows, csv = [], []
    for p in pols:
        cells = []
        for sc in scen + ["all"]:
            r = S.loc[(p, sc)]
            c = f"{r.return_balanced_mean:.1f}"
            c = f"**{c}**" if best[sc] == p else c
            cells.append(f"{c} ({r.sla_pct_mean:.1f} %, {r.mean_servers_mean:.2f})")
            csv.append({"policy": p, "scenario": sc, "return_balanced": r.return_balanced_mean, "sla_pct": r.sla_pct_mean,
                        "mean_servers": r.mean_servers_mean})
        rows.append([policy_label(p)] + cells)
    md = ("**Table 4 — Balanced return by scenario, with SLA % and mean servers** (agents trained under balanced; "
          f"{N_PER} test traces per scenario, {N_ALL} pooled; agents averaged over 3 training seeds; **bold** = best return in the "
          "column)\n\n" + R.md_table(["policy"] + scen + ["all"], rows))
    return md, pd.DataFrame(csv)


def table_paired(ep, scen) -> tuple[str, pd.DataFrame]:
    comps = [("dqn_balanced", "q_learning_balanced"), ("dqn_balanced", "threshold"), ("q_learning_balanced", "threshold"),
             ("dqn_balanced", "static_p95"), ("dqn_balanced", "static_p95_pooled"),
             ("q_learning_balanced", "static_p95_pooled")]
    comps = [c for c in comps if set(c) <= set(ep.policy)]
    df = R.paired_rows(ep, comps, "return_balanced", scen)
    rows = [[f"{policy_label(r['a'])} − {policy_label(r['b'])}", f"{r['mean']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]",
             f"{r['median']:+.1f}", f"{r['wins']}/{r['n']}"] + [f"{r[f'mean_{sc}']:+.1f}" for sc in scen] for _, r in df.iterrows()]
    md = ("**Table 5 — Paired differences in balanced return on identical test traces** (A − B per trace, agents "
          f"averaged over their 3 training seeds; pooled: mean and 95 % t-interval over {N_ALL} traces, median, "
          f"traces where A is strictly better; per scenario: mean over its {N_PER} traces; positive = A better)\n\n"
          + R.md_table(["A − B", "pooled [95 % CI]", "median", "A better"] + [f"Δ {sc}" for sc in scen], rows))
    return md, df


def table_unseen(S, ep, prs) -> tuple[str, pd.DataFrame]:
    from autoscale_rl.experiments import paired_difference, per_trace
    rows, csv = [], []
    held = sorted({x for h, _ in prs for x in h.exclude_scenarios}, key=["spike", "peak", "steady", "gradual", "low"].index)
    for sc in held:
        pt = per_trace(ep[ep.scenario == sc], "return_balanced")
        entries = []
        for agent in ("dqn", "q_learning"):
            for h, i in prs:
                if h.agent == agent and sc in h.exclude_scenarios:
                    entries += [(f"{NAME[agent]}, trained on all 5", i.id, None), (f"{NAME[agent]}, **{sc} unseen**", h.id, i.id)]
        static_no = f"static_p95_no_{sc}"
        entries += [("CPU threshold", "threshold", None), (f"static p95 fitted without {sc}", static_no, None)]
        for lab, pol, ind in entries:
            if (pol, sc) not in S.index:
                continue
            r = S.loc[(pol, sc)]
            d_ind = paired_difference(pt[pol], pt[ind]) if ind else None
            d_thr = paired_difference(pt[pol], pt["threshold"]) if ind else None
            rows.append([sc, lab, R.fmt(r.return_balanced_mean, r.return_balanced_std, 1),
                         R.fmt(r.sla_pct_mean, r.sla_pct_std, 2), R.fmt(r.mean_servers_mean, r.mean_servers_std, 2),
                         f"{d_ind['mean']:+.1f} [{d_ind['lo']:+.1f}, {d_ind['hi']:+.1f}] ({d_ind['wins']}/{d_ind['n']})" if ind else "",
                         f"{d_thr['mean']:+.1f} [{d_thr['lo']:+.1f}, {d_thr['hi']:+.1f}] ({d_thr['wins']}/{d_thr['n']})" if ind else ""])
            csv.append({"held_out": sc, "policy": pol, "return_balanced_mean": r.return_balanced_mean,
                        "return_balanced_std": r.return_balanced_std, "sla_pct_mean": r.sla_pct_mean,
                        "mean_servers_mean": r.mean_servers_mean,
                        **({"vs_all5_mean": d_ind["mean"], "vs_all5_lo": d_ind["lo"], "vs_all5_hi": d_ind["hi"],
                            "vs_threshold_mean": d_thr["mean"], "vs_threshold_lo": d_thr["lo"],
                            "vs_threshold_hi": d_thr["hi"]} if ind else {})})
    md = (f"**Table 6 — Unseen-workload test on the held-out scenario** ({N_PER} test traces of the held-out scenario; "
          "agents: mean ± std over 3 training seeds; baselines: over traces. Paired columns: the unseen agent minus the "
          "same agent trained on all 5 scenarios / minus the threshold, balanced return, 95 % t-interval over the 10 "
          "traces, traces strictly better)\n\n"
          + R.md_table(["held out", "policy", "R balanced", "SLA %", "mean servers", "unseen − all 5", "unseen − threshold"],
                       rows))
    return md, pd.DataFrame(csv)


def table_cross(S, cross, diag, study, agents, presets, cfg) -> str:
    C = cross.set_index(["agent", "trained"])
    overall = {p: max([(C.loc[(a, t), f"{p}_mean"], f"{a}/{t}") for a in agents for t in presets]
                      + [(S.loc[(b, "all"), f"return_{p}_mean"], b) for b in ("threshold", "static_p95_pooled")])[1]
               for p in presets}
    rows = []
    for a in agents:
        best = {p: max(presets, key=lambda t: C.loc[(a, t), f"{p}_mean"]) for p in presets}
        for t in presets:
            cells = []
            for p in presets:
                c = R.fmt(C.loc[(a, t), f"{p}_mean"], C.loc[(a, t), f"{p}_std"], 1)
                cells.append((f"**{c}**" if best[p] == t else c) + (" ★" if overall[p] == f"{a}/{t}" else ""))
            r = S.loc[(study[(a, t)].id, "all")]
            rows.append([NAME[a], f"{t} (λ {lam(cfg, t):g})"] + cells + [f"{r.sla_pct_mean:.2f}", f"{r.mean_servers_mean:.2f}"])
    for b in ("threshold", "static_p95_pooled"):
        r = S.loc[(b, "all")]
        rows.append([policy_label(b), "—"] + [R.fmt(r[f"return_{p}_mean"], r[f"return_{p}_std"], 1)
                                              + (" ★" if overall[p] == b else "") for p in presets]
                    + [f"{r.sla_pct_mean:.2f}", f"{r.mean_servers_mean:.2f}"])
    v = diag.drop_duplicates(["agent", "scored"])
    note = "; ".join(f"{NAME[r.agent]} scored under {r.scored}: {r.verdict}" for r in v.itertuples())
    return (f"**Table 7 — Reward-design study: each training (rows) scored under each preset (columns)** ({N_ALL} pooled "
            "test traces; mean ± std over 3 training seeds, baselines over traces; compare within a column. **Bold** = "
            "best of that agent's three trainings; ★ = best policy in the column. Paired diagonal check (is the agent "
            f"trained under B the best of its trainings under B?): {note}.)\n\n"
            + R.md_table(["agent", "trained under"] + [f"scored: {p}" for p in presets] + ["SLA %", "mean servers"], rows))


def table_reference(ref, S, study, agents, presets) -> tuple[str, pd.DataFrame]:
    g = ref.groupby("policy", sort=False)
    labels = {"oracle": "oracle: exactly the servers needed, clairvoyant (not a policy)",
              "lag1": "oracle one step late", "static_min": "one server all day"}
    rows, csv = [], []
    for name, lab in labels.items():
        x = g.get_group(name)
        rows.append([lab, f"{x.sla_pct.mean():.2f}", f"{x.dropped_pct.mean():.2f}", f"{x.mean_servers.mean():.2f}"]
                    + [f"{x[f'return_{p}'].mean():.1f}" for p in presets])
        csv.append({"policy": name, **{c: x[c].mean() for c in ["sla_pct", "dropped_pct", "mean_servers"]
                                       + [f"return_{p}" for p in presets]}})
    for a in agents:
        r = S.loc[(study[(a, presets[0])].id, "all")]
        rows.append([f"{NAME[a]} trained under {presets[0]}", f"{r.sla_pct_mean:.2f}", f"{r.dropped_pct_mean:.2f}",
                     f"{r.mean_servers_mean:.2f}"] + [f"{r[f'return_{p}_mean']:.1f}" for p in presets])
    o, m = g.get_group("oracle")[f"return_{presets[0]}"].mean(), g.get_group("static_min")[f"return_{presets[0]}"].mean()
    note = (f" Under {presets[0]} one server all day ({m:.1f}) beats the zero-violation oracle ({o:.1f}): that reward's "
            "optimum is to under-serve." if m > o else "")
    md = (f"**Table 8 — Reference allocations scored under each preset** (same {N_ALL} test traces, computed with the "
          f"simulator directly).{note}\n\n"
          + R.md_table(["allocation", "SLA %", "dropped %", "mean servers"] + [f"R {p}" for p in presets], rows))
    return md, pd.DataFrame(csv)


def table_per_seed(ps) -> str:
    rows = [[r.experiment, f"{r.preset}" + (f", no {r.exclude}" if r.exclude else ""), r.train_seed,
             f"{r.return_own:.1f}", f"{r.sla_pct:.2f}", f"{r.mean_servers:.2f}", f"{r.scaling_actions:.1f}",
             f"{r.reversal_pct:.0f}", f"{r.train_seconds:.0f}" if np.isfinite(r.train_seconds) else "—"]
            for r in ps.itertuples()]
    return (f"**Table A1 — Every training seed** (all {N_ALL} test traces pooled; R own = return under the preset the agent "
            "was trained with; train time from the project machine's run log)\n\n"
            + R.md_table(["experiment", "preset / held out", "seed", "R own", "SLA %", "mean servers",
                          "scaling actions/day", "undone %", "train s"], rows) if rows else "")


# --------------------------------------------------------------------------- consistency with the module tables
def consistency(S, cross, ref, tables: Path) -> pd.DataFrame:
    """Regenerated numbers vs the CSVs the earlier modules wrote (results/tables)."""
    Sr = S.reset_index()
    rename = {"q_learning": "q_learning_balanced", "dqn": "dqn_balanced"}
    checks = [
        ("Module 5 baselines (Tables E-G)", "baselines_summary.csv", ["threshold", "static_p95", "static_max", "random"], {}),
        ("Module 6 Q-Learning (Tables I-M)", "q_learning_summary.csv", ["q_learning", "threshold", "static_p95", "static_max",
                                                                     "random"], rename),
        ("Module 7 DQN (Tables P-V)", "dqn_summary.csv", ["dqn", "q_learning", "threshold", "static_p95", "static_max",
                                                         "random"], rename),
        ("Module 8 unseen workloads (Tables 8.1-8.5)", "unseen_summary.csv", None, {}),
        ("Module 9 reward study (Tables 9.2-9.6)", "reward_summary.csv", None, {}),
    ]
    rows = []
    for name, f, pols, ren in checks:
        p = tables / f
        if not p.exists():
            rows.append({"check": name, "file": f, "rows": 0, "cells": 0, "max_abs_diff": np.nan, "verdict": "not found"})
            continue
        old = pd.read_csv(p)
        if pols is not None:
            old = old[old.policy.isin(pols)]
        old = old.assign(policy=old.policy.replace(ren))
        c = R.compare_frames(Sr, old, ["policy", "scenario"])
        v = R.verdict(c["max_abs_diff"])
        rows.append({"check": name, "file": f, "rows": c["rows"], "cells": c["cells"], "max_abs_diff": c["max_abs_diff"],
                     "verdict": v if not c["missing_rows"] else f"{v}; {c['missing_rows']} rows of the file not regenerated"})
    for name, f, new, keys in (("Module 9 cross-scoring (Table 9.3)", "reward_cross.csv", cross, ["agent", "trained"]),
                               ("Module 9 reference allocations (Table 9.7)", "reward_reference.csv", ref,
                                ["policy", "scenario", "workload_seed"])):
        p = tables / f
        if not p.exists():
            rows.append({"check": name, "file": f, "rows": 0, "cells": 0, "max_abs_diff": np.nan, "verdict": "not found"})
            continue
        old = pd.read_csv(p)
        cols = [c for c in new.columns if c not in keys and pd.api.types.is_numeric_dtype(new[c]) and c in old.columns]
        c = R.compare_frames(new, old, keys, cols)
        v = R.verdict(c["max_abs_diff"])
        rows.append({"check": name, "file": f, "rows": c["rows"], "cells": c["cells"], "max_abs_diff": c["max_abs_diff"],
                     "verdict": v if not c["missing_rows"] else f"{v}; {c['missing_rows']} rows of the file not regenerated"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
FIGURES = [
    # (file, caption, data, earlier-module figure)
    ("fig01_workloads.png",
     "The five workload scenarios: demand on the first test trace of each (one simulated day, 5-minute steps). The "
     "dashed line is the largest demand the maximum cluster serves within the SLA; every trace stays below it.",
     "workload generator, test seed 2^30", "Module 2 workloads.png (seed 0)"),
    ("fig02_learning_curves.png",
     "Learning under the balanced reward. (a) Training return (rolling mean, ε-greedy). (b) Greedy return and (c) "
     "SLA-violation rate on the validation traces, mean ± std over three training seeds, with the baselines on the same "
     "validation traces.",
     "results/experiments/{q_learning,dqn}_balanced/{history,validation}.csv; baselines re-run on validation traces",
     "Module 7 dqn_curve.png"),
    ("fig03_vs_baselines.png",
     "Test-trace metrics per scenario under the balanced reward: SLA-violation rate, mean servers, scaling actions per "
     "day, share of scaling actions undone on the next step, and balanced return (agents: mean ± std over training seeds; "
     "baselines: over traces).",
     "results/experiments/{dqn,q_learning}_balanced, _baselines", "Module 7 dqn_vs_baselines.png"),
    ("fig04_rollout_peak.png",
     "One peak test day (e-commerce daily cycle with an evening surge): demand and the request rate each policy serves "
     "within the SLA, CPU load, server count with the minimum violation-free allocation, and cumulative balanced reward. "
     "Agents trained under balanced, training seed 0.",
     "per-step traces, test seed 2^30", "Module 6/7 *_rollout_peak.png"),
    ("fig05_rollout_spike.png",
     "One spike test day (sudden bursts), same panels as Figure 4.",
     "per-step traces, test seed 2^30", "Module 7 dqn_rollout_spike.png"),
    ("fig06_unseen.png",
     "Unseen-workload test: balanced return, SLA-violation rate and mean servers on the 10 test traces of the held-out "
     "scenario. Hatched: never trained on that scenario (agents) or fitted without it (static plan). Whiskers: std over "
     "training seeds (agents) or traces (baselines).",
     "results/experiments/*_no_{spike,peak}, _baselines", "Module 8 Figure 8.1"),
    ("fig07_reward_frontier.png",
     "Cost–SLA operating points of both agents under the three reward presets (test traces; whiskers: std over training "
     "seeds; lower-left is better). Panel 1: full range; other panels: λ = 1 and 4 only, pooled and per scenario, with "
     "the off-scale cost-focused points printed as text.",
     "results/experiments/*_{cost_focused,balanced,sla_focused}, _baselines", "Module 9 Figure 9.1 (labels fixed)"),
    ("fig08_reward_rollout_peak.png",
     "One peak test day under each training preset: demand and the request rate each agent serves within the SLA, with "
     "the CPU threshold for reference (training seed 0).",
     "per-step traces, test seed 2^30", "Module 9 Figure 9.2"),
    ("fig09_reward_curves.png",
     "Greedy validation return during training under each preset (validation traces; mean ± std over three training "
     "seeds; y-scales differ by preset).",
     "results/experiments/*/validation.csv", "Module 9 Figure 9.3"),
    ("fig10_extras.png",
     "Module 12 extras (test traces; whiskers: std over training seeds). (a) Mean servers and SLA-violation rate of "
     "each agent trained under λ = 0.5 (cost_leaning, large dot), 1 and 4, with the CPU threshold and the pooled "
     "static plan; the collapsed λ = 0.25 points are off-scale and printed as text. (b) Scaling actions per day, (c) "
     "share of scaling actions undone on the next step and (d) balanced return of the agents trained under balanced "
     "with w_chg 0.05 (solid) and 0.2 (hatched / open); dashed line: CPU threshold.",
     "results/experiments/*_{cost_focused,cost_leaning,balanced,sla_focused,balanced_chg}, _baselines",
     "new in Module 12"),
]


def fig_workloads(cfg, path):
    import matplotlib.pyplot as plt
    import train_q_learning as tq
    from autoscale_rl.workloads import generate_workload
    cl, wl = cfg.cluster, cfg.workload
    k = cfg.evaluation.seeds[0]
    scen = list(cfg.evaluation.scenarios)
    fig, axes = plt.subplots(len(scen), 1, figsize=(10, 1.9 * len(scen)), sharex=True, sharey=True)
    cap = cl.max_feasible_demand
    for ax, sc in zip(axes, scen):
        d = generate_workload(sc, seed=int(k), cluster=cl, workload=wl)
        h = np.arange(len(d)) * wl.step_minutes / 60.0
        ax.fill_between(h, 0, d, color="#d9d9d4", lw=0)
        ax.plot(h, d, color=tq.INK, lw=1.0)
        ax.axhline(cap, color=tq.MUTED, lw=1, ls="--")
        ax.set_title(sc, loc="left", fontsize=10)
        ax.set_ylabel("req/s")
        tq.style(ax)
    axes[0].text(24, cap, f"{cl.max_servers} servers × {cl.server_capacity:g} req/s × {cl.sla_util:g} = {cap:g} req/s",
                 ha="right", va="bottom", fontsize=8, color=tq.MUTED)
    axes[-1].set_xlabel("hour of day")
    axes[-1].set_xticks(range(0, 25, 3))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_by_scenario(summ, path, scenarios, pols):
    """Module 7's per-scenario bar figure (train_dqn.fig_vs_baselines) for the report: same panels, palette and
    order, but whiskers never go below zero on non-negative metrics (as in the Module 5 figures)."""
    import matplotlib.pyplot as plt
    import train_dqn as td
    tq = td.tq
    panels = [("sla_pct", "SLA-violation steps (%)"), ("mean_servers", "mean servers"),
              ("scaling_actions", "scaling actions per day"), ("reversal_pct", "changes undone next step (%)"),
              ("return_balanced", "return (balanced)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(19, 4.2))
    x = np.arange(len(scenarios) + 1)
    w = 0.8 / len(pols)
    for ax, (m, lab) in zip(axes, panels):
        for i, p in enumerate(pols):
            r = summ[summ.policy == p].set_index("scenario").loc[list(scenarios) + ["all"]]
            mean, sd = r[f"{m}_mean"].to_numpy(), np.nan_to_num(r[f"{m}_std"].to_numpy())
            lower = sd if m.startswith("return") else np.minimum(mean, sd)
            ax.bar(x + (i - (len(pols) - 1) / 2) * w, mean, w * 0.9, yerr=[lower, sd], color=tq.COLORS[p],
                   label=td.LABEL[p], error_kw={"lw": 0.8, "ecolor": tq.MUTED, "capsize": 2})
        ax.set_xticks(x, list(scenarios) + ["all"], rotation=30)
        ax.set_title(lab, loc="left", fontsize=11)
        tq.style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(pols), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(cfg, root, out_fig, S, specs, study, agents, presets, prs, base_val):
    import matplotlib
    matplotlib.use("Agg")
    import report_reward_study as rr
    import report_unseen as ru
    import train_dqn as td                          # sets the DQN colour in the shared palette
    scen = list(cfg.evaluation.scenarios)
    k = cfg.evaluation.seeds[0]
    root = Path(root)
    made = []

    fig_workloads(cfg, out_fig / FIGURES[0][0]); made.append(FIGURES[0][0])

    if {"dqn_balanced", "q_learning_balanced"} <= set(specs):
        res = {i: load_results(root, i) for i in ("dqn_balanced", "q_learning_balanced")}
        n_seeds = len(specs["dqn_balanced"].seeds)
        td.fig_learning_curve(res["dqn_balanced"]["history"], res["dqn_balanced"]["validation"],
                              res["q_learning_balanced"]["history"], res["q_learning_balanced"]["validation"],
                              base_val, out_fig / FIGURES[1][0], base_val.loc["random", "return_env_mean"], n_seeds)
        made.append(FIGURES[1][0])
        summ = S.reset_index()
        summ = summ.assign(policy=summ.policy.replace({"dqn_balanced": "dqn", "q_learning_balanced": "q_learning"}))
        fig_by_scenario(summ, out_fig / FIGURES[2][0], scen, ["dqn", "q_learning", "threshold", "static_p95"])
        made.append(FIGURES[2][0])
        for (f, *_), sc in ((FIGURES[3], "peak"), (FIGURES[4], "spike")):
            s0 = specs["dqn_balanced"].seeds[0]
            trs = {"dqn": pd.read_csv(root / "dqn_balanced" / f"seed{s0}" / "traces" / f"dqn_balanced__{sc}__{k}.csv"),
                   "q_learning": pd.read_csv(root / "q_learning_balanced" / f"seed{s0}" / "traces"
                                             / f"q_learning_balanced__{sc}__{k}.csv"),
                   "threshold": pd.read_csv(root / "_baselines" / "traces" / f"threshold__{sc}__{k}.csv")}
            td.fig_rollout(trs, cfg.cluster, out_fig / f,
                           f"'{sc}' test trace {k}: DQN and Q-Learning (balanced, training seed {s0}) vs CPU threshold")
            made.append(f)
    if prs:
        ru.fig_bars(S, prs, out_fig / FIGURES[5][0], fig_title=None)
        made.append(FIGURES[5][0])
    if agents:
        rr.fig_frontier(S, study, agents, presets, scen, cfg, out_fig / FIGURES[6][0], fig_title=None)
        rr.fig_rollout(root, study, agents, presets, cfg, "peak", out_fig / FIGURES[7][0], fig_title=None)
        res = {r.id: load_results(root, r.id) for r in study.values()}
        rr.fig_curves(res, study, agents, presets, cfg, out_fig / FIGURES[8][0], fig_title=None)
        made += [FIGURES[6][0], FIGURES[7][0], FIGURES[8][0]]
    return made


def captions_md(made) -> str:
    lines = ["# Report figures (Module 10)", "",
             "Regenerated by `python scripts/make_report_figures.py` from `results/`. Every number is on the test "
             "traces (2^30 + i) unless the caption says validation.", ""]
    for n, (f, cap, data, old) in enumerate(FIGURES, start=1):
        if n > N_CORE_FIGURES and f not in made:
            continue                                # optional Module 12 figure: listed only when generated
        status = "" if f in made else " — **not generated (inputs missing)**"
        lines += [f"**Figure {n}** — `figures/{f}`{status}", "", cap, "", f"*Data:* {data}. *Replaces:* {old}.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- Module 12 extras
def load_extras(a, cfg, registry, root, agent_ep, base_ep):
    """Extras config, registry, finished ids and the combined episodes with returns under every known preset.
    Returns None when the extras files or results are absent (Tables 1-8 are never affected)."""
    from autoscale_rl.reward import EXTRA_PRESETS
    if not (Path(a.extras_config).exists() and Path(a.extras_registry).exists()):
        return None
    ereg = load_registry(a.extras_registry)
    clash = sorted(set(ereg) & set(registry))
    if clash:
        raise SystemExit(f"extras registry reuses registry ids {clash}")
    ids = R.finished_experiments(root, list(ereg))
    if not ids:
        return None
    ecfg = load_config(a.extras_config)
    check_preset_consistency(ecfg)
    diff = X.same_setup_except_presets(cfg, ecfg)
    if diff:
        raise SystemExit(f"{a.extras_config} differs from {a.config} in {diff}; the extras must change only the "
                         "reward preset")
    ex_ep, _ = R.load_episodes(root, ids)
    n_max = cfg.cluster.max_servers
    agent_all = X.add_returns(pd.concat([agent_ep, ex_ep], ignore_index=True), EXTRA_PRESETS, n_max)
    base_all = X.add_returns(base_ep, EXTRA_PRESETS, n_max)
    metrics = R.REPORT_METRICS + tuple(f"return_{p}" for p in EXTRA_PRESETS) + ("reversals",)
    summ = R.summary_table(agent_all, base_all, metrics)
    specs = {i: ereg[i].resolve(ecfg) for i in ids}
    allspecs = {**{i: registry[i] for i in R.finished_experiments(root, list(registry))}, **{i: ereg[i] for i in ids}}
    study = study_specs(allspecs, ecfg)
    return {"cfg": ecfg, "ids": ids, "specs": specs, "agent_ep": agent_all, "base_ep": base_all,
            "ep": R.all_episodes(agent_all, base_all), "summary": summ, "S": summ.set_index(["policy", "scenario"]),
            "study": study, "ex_ep": X.add_returns(ex_ep, EXTRA_PRESETS, n_max)}


def table_cost_leaning(E, cfg) -> tuple[str, pd.DataFrame]:
    """Table 9: each agent along the lambda path, scored under cost_leaning and balanced, plus baselines and the
    reference allocations under cost_leaning."""
    S, study, ecfg = E["S"], E["study"], E["cfg"]
    lam_of = {p: ecfg.reward.presets[p].w_sla for p in LAMBDA_PATH}
    cols = [("return_cost_leaning", 1), ("return_balanced", 1), ("sla_pct", 2), ("dropped_pct", 2), ("under_pct", 1),
            ("mean_servers", 2), ("cost", 0)]
    rows, csv = [], []
    agents = [a for a in ("q_learning", "dqn") if (a, "cost_leaning") in study]
    for a in agents:
        for p in LAMBDA_PATH:
            if (a, p) not in study or (study[(a, p)].id, "all") not in S.index:
                continue
            pid = study[(a, p)].id
            r = S.loc[(pid, "all")]
            lab = f"{p} (λ {lam_of[p]:g})"
            rows.append([NAME[a], f"**{lab}**" if p == "cost_leaning" else lab]
                        + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in cols])
            csv.append({"policy": pid, "agent": a, "trained": p, "lambda": lam_of[p],
                        **{f"{m}_{s}": r[f"{m}_{s}"] for m, _ in cols for s in ("mean", "std")}})
    for b in ("threshold", "static_p95_pooled"):
        r = S.loc[(b, "all")]
        rows.append([policy_label(b), "—"] + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in cols])
        csv.append({"policy": b, "agent": "baseline", "trained": "",
                    **{f"{m}_{s}": r[f"{m}_{s}"] for m, _ in cols for s in ("mean", "std")}})
    # reference allocations under cost_leaning (simulator only)
    ref = reference_allocations(cfg, presets={p: ecfg.reward.presets[p] for p in ("cost_leaning", "balanced")})
    g = ref.groupby("policy")
    for name, lab in (("oracle", "oracle (clairvoyant, not a policy)"), ("static_min", "one server all day")):
        x = g.get_group(name)
        rows.append([lab, "—", f"{x.return_cost_leaning.mean():.1f}", f"{x.return_balanced.mean():.1f}",
                     f"{x.sla_pct.mean():.2f}", f"{x.dropped_pct.mean():.2f}", "", f"{x.mean_servers.mean():.2f}", ""])
        csv.append({"policy": f"reference_{name}", "agent": "reference", "trained": "",
                    "return_cost_leaning_mean": x.return_cost_leaning.mean(), "return_balanced_mean": x.return_balanced.mean(),
                    "sla_pct_mean": x.sla_pct.mean(), "dropped_pct_mean": x.dropped_pct.mean(),
                    "mean_servers_mean": x.mean_servers.mean()})
    o, m = g.get_group("oracle").return_cost_leaning.mean(), g.get_group("static_min").return_cost_leaning.mean()
    # diagonal: under cost_leaning, is the cost_leaning training the best of the agent's trainings? (paired)
    notes = []
    ep = E["ep"]
    for a in agents:
        own = study[(a, "cost_leaning")].id
        for p in ("cost_focused", "balanced"):
            if (a, p) in study:
                d = X.paired_metrics(ep, own, study[(a, p)].id, ["return_cost_leaning"]).iloc[0]
                notes.append(f"{NAME[a]} λ 0.5 − λ {lam_of[p]:g}: {d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] "
                             f"({d['wins']}/{d['n']})")
    md = (f"**Table 9 — Cost-leaning reward (λ = w_sla = w_drop = 0.5) on the λ path** ({N_ALL} pooled test traces; agents: "
          "mean ± std over 3 training seeds, baselines over traces. R cost_leaning = return under λ 0.5, derived exactly "
          "from the logged counts (Table A5). Under λ 0.5 one SLA-violation step costs "
          f"{ecfg.reward.presets['cost_leaning'].w_sla * cfg.cluster.max_servers / ecfg.reward.presets['cost_leaning'].w_cost:g} "
          f"server-steps; the zero-violation oracle scores {o:.1f} and one server all day {m:.1f}"
          + (", so under-serving is no longer this reward's optimum" if o > m else ", so under-serving is still this reward's optimum")
          + ". Paired under λ 0.5, own training minus the other training, 95 % CI, traces better: "
          + "; ".join(notes) + ".)\n\n"
          + R.md_table(["agent", "trained under", "R cost_leaning", "R balanced", "SLA %", "dropped %",
                        "under-provisioned %", "mean servers", "cost (server-steps/day)"], rows))
    return md, pd.DataFrame(csv)


def table_change_penalty(E) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Table 10: balanced (w_chg 0.05) vs balanced_chg (w_chg 0.2) for each agent, plus paired differences."""
    S, study, ep = E["S"], E["study"], E["ep"]
    wchg = {p: E["cfg"].reward.presets[p].w_chg for p in ("balanced", "balanced_chg")}
    cols = [("scaling_actions", 1), ("reversals", 1), ("reversal_pct", 0), ("return_balanced", 1),
            ("return_balanced_chg", 1), ("sla_pct", 2), ("dropped_pct", 2), ("mean_servers", 2)]
    agents = [a for a in ("q_learning", "dqn") if (a, "balanced_chg") in study and (a, "balanced") in study]
    rows, csv = [], []
    for a in agents:
        for p in ("balanced", "balanced_chg"):
            pid = study[(a, p)].id
            r = S.loc[(pid, "all")]
            rows.append([NAME[a], f"{wchg[p]:g}"] + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in cols])
            csv.append({"policy": pid, "agent": a, "w_chg": wchg[p],
                        **{f"{m}_{s}": r[f"{m}_{s}"] for m, _ in cols for s in ("mean", "std")}})
    r = S.loc[("threshold", "all")]
    rows.append([policy_label("threshold"), "—"] + [R.fmt(r[f"{m}_mean"], r[f"{m}_std"], d) for m, d in cols])
    pm = ["scaling_actions", "reversal_pct", "return_balanced", "sla_pct", "dropped_pct", "mean_servers"]
    pair = pd.concat([X.paired_metrics(ep, study[(a, "balanced_chg")].id, study[(a, "balanced")].id, pm)
                      .assign(agent=a) for a in agents], ignore_index=True) if agents else pd.DataFrame()
    prow = []
    for a in agents:
        q = pair[pair.agent == a].set_index("metric")
        prow.append([NAME[a]] + [f"{q.loc[m, 'mean']:+.{d}f} [{q.loc[m, 'lo']:+.{d}f}, {q.loc[m, 'hi']:+.{d}f}]"
                                 for m, d in zip(pm, (1, 0, 1, 2, 2, 2))])
    md = (f"**Table 10 — Change penalty and oscillation: balanced reward with w_chg {wchg['balanced']:g} vs "
          f"{wchg['balanced_chg']:g}** ({N_ALL} pooled test traces; agents: mean ± std over 3 training seeds. "
          "reversals = scaling actions that undo the previous step's change, per day; undone % = reversals / scaling "
          "actions. R balanced is the original objective; R balanced_chg the reward the second training optimised, "
          "derived exactly from the logged counts (Table A5).)\n\n"
          + R.md_table(["agent", "w_chg", "scaling actions/day", "reversals/day", "undone next step %", "R balanced",
                        "R balanced_chg", "SLA %", "dropped %", "mean servers"], rows)
          + f"\n\n*Paired difference, w_chg {wchg['balanced_chg']:g} minus w_chg {wchg['balanced']:g}, same agent, on "
          f"identical test traces (each side averaged over its 3 training seeds; mean [95 % t-interval] over {N_ALL} "
          "traces; for R balanced positive = the larger penalty is better):*\n\n"
          + R.md_table(["agent", "Δ scaling actions/day", "Δ undone %", "Δ R balanced", "Δ SLA %", "Δ dropped %",
                        "Δ mean servers"], prow))
    return md, pd.DataFrame(csv), pair


def table_extras_per_seed(E, root) -> tuple[str, pd.DataFrame]:
    ps = R.per_seed_table(E["ex_ep"], root)
    rows = [[r.experiment, r.preset, r.train_seed, f"{r.return_own:.1f}", f"{r.return_balanced:.1f}", f"{r.sla_pct:.2f}",
             f"{r.mean_servers:.2f}", f"{r.scaling_actions:.1f}", f"{r.reversal_pct:.0f}",
             f"{r.train_seconds:.0f}" if np.isfinite(r.train_seconds) else "—"] for r in ps.itertuples()]
    return (f"**Table A4 — Module 12 extras, every training seed** (all {N_ALL} test traces pooled; R own = return under "
            "the training preset, i.e. return_env)\n\n"
            + R.md_table(["experiment", "preset", "seed", "R own", "R balanced", "SLA %", "mean servers",
                          "scaling actions/day", "undone %", "train s"], rows)), ps


def table_rescore(chk) -> str:
    return ("**Table A5 — Returns under the extra presets, derived from the logged counts, vs returns stored by the "
            "harness** (`autoscale_rl.extras.rescore`; every test episode of every policy; must be < 1e-9)\n\n"
            + R.md_table(["check", "episodes", "max abs difference", "ok"],
                         [[r.check, r.episodes, f"{r.max_abs_diff:.1e}", "yes" if r.ok else "NO"] for r in chk.itertuples()]))


def fig_extras(E, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    import train_dqn as td
    tq = td.tq
    S, study = E["S"], E["study"]
    lam_of = {p: E["cfg"].reward.presets[p].w_sla for p in LAMBDA_PATH}
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    # (a) lambda path; the cost_focused points (far off-scale, ~2 servers / ~70 % SLA) are printed as text
    ax = axes[0]
    off = []
    for a in ("q_learning", "dqn"):
        pts = [(p, S.loc[(study[(a, p)].id, "all")]) for p in LAMBDA_PATH if (a, p) in study]
        near = [(p, r) for p, r in pts if lam_of[p] >= 0.5]
        off += [f"{NAME[a]}: {r.mean_servers_mean:.2f} servers, {r.sla_pct_mean:.1f} % SLA" for p, r in pts if lam_of[p] < 0.5]
        x = [r.mean_servers_mean for _, r in near]
        y = [r.sla_pct_mean for _, r in near]
        ax.plot(x, y, color=tq.COLORS[a], lw=1.5, label=f"{NAME[a]} (λ 0.5 → 1 → 4)", zorder=2)
        ax.errorbar(x, y, xerr=[r.mean_servers_std for _, r in near],
                    yerr=[[min(r.sla_pct_std, 0.9 * r.sla_pct_mean) for _, r in near], [r.sla_pct_std for _, r in near]],
                    fmt="none", ecolor=tq.MUTED, lw=0.8, capsize=2, zorder=1)
        groups = []                     # points of one agent closer than 0.3 servers and 15 % SLA share one label
        for (p, r), xi, yi in zip(near, x, y):
            big = p == "cost_leaning"
            ax.scatter([xi], [yi], s=80 if big else 36, color=tq.COLORS[a], edgecolor="white", lw=1.5, zorder=3)
            for g in groups:
                if abs(g["x"] - xi) < 0.3 and abs(np.log(g["y"] / yi)) < 0.15:
                    g["lams"].append(lam_of[p])
                    break
            else:
                groups.append({"x": xi, "y": yi, "lams": [lam_of[p]], "big": big})
        dx, ha = (9, "left") if a == "q_learning" else (-9, "right")
        for k, g in enumerate(groups):
            up = k == 0                                  # first label (λ 0.5) above, later ones below the point
            ax.annotate("λ " + " / ".join(f"{v:g}" for v in g["lams"]), (g["x"], g["y"]), xytext=(dx, 5 if up else -5),
                        textcoords="offset points", ha=ha, va="bottom" if up else "top", fontsize=8.5, color=tq.INK,
                        fontweight="bold" if g["big"] else "normal")
    for b, mk in (("threshold", "s"), ("static_p95_pooled", "D")):
        r = S.loc[(b, "all")]
        ax.scatter([r.mean_servers_mean], [r.sla_pct_mean], marker=mk, s=40,
                   color=tq.COLORS.get(b, tq.COLORS.get("static_p95")), label=policy_label(b), zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(1, 25)
    ax.set_xlabel("mean servers")
    ax.set_ylabel("SLA-violation steps (%, log scale)")
    ax.set_title("(a) reward weight λ: servers vs SLA violations", loc="left", fontsize=11)
    if off:
        ax.text(0.02, 0.97, "off-scale, λ 0.25:\n" + "\n".join(off), transform=ax.transAxes, va="top", fontsize=8,
                color=tq.MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    tq.style(ax)
    # (b)-(d) change penalty
    agents = [a for a in ("q_learning", "dqn") if (a, "balanced_chg") in study]
    panels = [("scaling_actions", "(b) scaling actions per day"), ("reversal_pct", "(c) changes undone next step (%)"),
              ("return_balanced", "(d) balanced return (higher is better)")]
    for ax, (m, title) in zip(axes[1:], panels):
        xs, labels = [], []
        for i, a in enumerate(agents):
            for j, (p, hatch) in enumerate((("balanced", None), ("balanced_chg", "///"))):
                r = S.loc[(study[(a, p)].id, "all")]
                mean, sd = r[f"{m}_mean"], r[f"{m}_std"]
                xpos = i * 2.6 + j
                face = tq.COLORS[a] if hatch is None else "white"
                if m.startswith("return"):      # negative values: dots with whiskers on a zoomed axis, not bars
                    ax.errorbar([xpos], [mean], yerr=[[sd], [sd]], fmt="o", ms=8, mfc=face, mec=tq.COLORS[a], mew=1.6,
                                ecolor=tq.MUTED, elinewidth=0.8, capsize=3)
                else:
                    ax.bar(xpos, mean, 0.85, color=face, edgecolor=tq.COLORS[a], hatch=hatch, lw=1.2,
                           yerr=[[min(mean, sd)], [sd]], error_kw={"lw": 0.8, "ecolor": tq.MUTED, "capsize": 2})
                xs.append(xpos)
                labels.append(f"{NAME[a]}\nw_chg {E['cfg'].reward.presets[p].w_chg:g}")
        r = S.loc[("threshold", "all")]
        ax.axhline(r[f"{m}_mean"], color=tq.COLORS["threshold"], lw=1.2, ls="--", label="CPU threshold (mean)")
        ax.set_xticks(xs, labels, fontsize=8)
        ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
        ax.set_title(title, loc="left", fontsize=11)
        tq.style(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_extras(a, cfg, registry, root, out, agent_ep, base_ep):
    """Tables 9-10, A4-A5 and Figure 10. Returns (markdown parts, claims summary, claims episodes, made figures,
    rescoring ok) or None when no extras experiment has finished."""
    E = load_extras(a, cfg, registry, root, agent_ep, base_ep)
    if E is None:
        return None
    md = []
    if any(k[1] == "cost_leaning" for k in E["study"]):
        t9, c9 = table_cost_leaning(E, cfg)
        c9.to_csv(out / "tables" / "extras_cost_leaning.csv", index=False)
        md.append(t9)
    if any(k[1] == "balanced_chg" for k in E["study"]):
        t10, c10, p10 = table_change_penalty(E)
        c10.to_csv(out / "tables" / "extras_change_penalty.csv", index=False)
        p10.to_csv(out / "tables" / "extras_change_penalty_paired.csv", index=False)
        md.append(t10)
    tA4, ps = table_extras_per_seed(E, root)
    ps.to_csv(out / "tables" / "extras_per_seed.csv", index=False)
    chk = X.rescore_check(E["ep"], cfg.cluster.max_servers)
    chk.to_csv(out / "tables" / "extras_rescore_check.csv", index=False)
    md += [tA4, table_rescore(chk)]
    E["summary"].to_csv(out / "tables" / "extras_summary.csv", index=False)
    made = []
    if not a.no_plots and all((ag, p) in E["study"] for ag in ("q_learning", "dqn")
                              for p in ("cost_leaning", "balanced_chg", "balanced")):
        fig_extras(E, out / "figures" / "fig10_extras.png")
        made.append("fig10_extras.png")
    return md, E["summary"], E["ep"], made, bool(chk.ok.all())


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_YAML))
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--tables", default=str(ROOT / "results" / "tables"), help="Module 5-9 tables (consistency check)")
    ap.add_argument("--claims", default=str(R.DEFAULT_CLAIMS))
    ap.add_argument("--out", default=str(ROOT / "results" / "report"))
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--extras-config", default=str(EXTRAS_CONFIG), help="Module 12 extras config (overlay)")
    ap.add_argument("--extras-registry", default=str(EXTRAS_REGISTRY), help="Module 12 extras registry")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    check_preset_consistency(cfg)
    presets = preset_order(cfg)
    scen = list(cfg.evaluation.scenarios)
    n_traces = len(scen) * len(cfg.evaluation.seeds)
    global N_PER, N_ALL
    N_PER, N_ALL = len(cfg.evaluation.seeds), n_traces
    root, out = Path(a.root), Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    registry = load_registry(a.registry)
    ids = R.finished_experiments(root, list(registry))
    if not ids:
        raise SystemExit(f"no finished experiments under {root}; run scripts/run_experiments.py first")
    specs = {i: registry[i].resolve(cfg) for i in ids}
    agent_ep, base_ep = R.load_episodes(root, ids)
    summary = R.summary_table(agent_ep, base_ep)
    summary.to_csv(out / "tables" / "summary_all.csv", index=False)
    S = summary.set_index(["policy", "scenario"])
    ep = R.all_episodes(agent_ep, base_ep)
    study = {k: v for k, v in study_specs({i: registry[i] for i in ids}, cfg).items()}
    agents = complete_agents(study, presets)
    study = {k: v for k, v in study.items() if k[0] in agents}
    import report_unseen as ru
    prs = ru.pairs({i: registry[i] for i in ids}, cfg)

    md = [table_setup(cfg)]
    t2, cons = table_consolidated(S, presets, n_traces)
    cons.to_csv(out / "tables" / "consolidated.csv", index=False)
    md += [t2, table_resources(S)]
    t4, per_sc = table_per_scenario(S, scen)
    per_sc.to_csv(out / "tables" / "per_scenario.csv", index=False)
    md.append(t4)
    t5, paired = table_paired(ep, scen)
    paired.to_csv(out / "tables" / "paired_balanced.csv", index=False)
    md.append(t5)
    if prs:
        t6, uns = table_unseen(S, ep, prs)
        uns.to_csv(out / "tables" / "unseen.csv", index=False)
        md.append(t6)
    cross = cross_scores(agent_ep, study, presets) if agents else pd.DataFrame()
    ref = reference_allocations(cfg)
    if agents:
        diag = diagonal_check(agent_ep, study, presets, agents)
        cross.to_csv(out / "tables" / "cross.csv", index=False)
        md.append(table_cross(S, cross, diag, study, agents, presets, cfg))
        t8, refm = table_reference(ref, S, study, agents, presets)
        refm.to_csv(out / "tables" / "reference.csv", index=False)
        md.append(t8)
    ps = R.per_seed_table(agent_ep, root)
    ps.to_csv(out / "tables" / "per_seed.csv", index=False)
    md.append(table_per_seed(ps))

    con = consistency(S, cross, ref, Path(a.tables))
    con.to_csv(out / "tables" / "consistency.csv", index=False)
    md.append("**Table A2 — Regenerated numbers vs the tables the earlier modules wrote** (`results/tables/`; cells = "
              "numeric cells present in both, rows matched on policy and scenario)\n\n"
              + R.md_table(["check", "file", "rows", "cells", "max abs difference", "verdict"],
                           [[r.check, r.file, r.rows, r.cells, f"{r.max_abs_diff:.1e}" if np.isfinite(r.max_abs_diff) else "—",
                             r.verdict] for r in con.itertuples()]))
    # Module 12 extras: Tables 9-10, A4-A5 (appended after A3 in report_tables.md). Tables 1-8 / A1-A3 above are
    # built before and without them. Claims are checked on the summary extended with the extras (same values
    # for every earlier policy and metric) so the final report can quote extras numbers too.
    extras = make_extras(a, cfg, registry, root, out, agent_ep, base_ep)
    claim_summary, claim_ep, claim_ref = summary, ep, ref
    if extras is not None:
        from autoscale_rl.reward import EXTRA_PRESETS
        claim_summary, claim_ep = extras[1], extras[2]
        claim_ref = reference_allocations(cfg, presets={**cfg.reward.presets, **EXTRA_PRESETS})
    claims = R.check_claims(R.load_claims(a.claims), claim_summary, claim_ep, claim_ref)
    claims.to_csv(out / "tables" / "claims_check.csv", index=False)
    claims["module"] = claims["id"].str.split("-").str[0].str.upper()
    by = claims.groupby("module", sort=False)["status"].value_counts().unstack(fill_value=0)
    rows = [[m] + [int(by.loc[m].get(s, 0)) for s in ("ok", "rounding tie", "MISMATCH", "missing")] for m in by.index]
    bad = claims[claims.status != "ok"]
    md.append("**Table A3 — Numbers quoted in the feature reports, re-derived from results/** "
              f"(`configs/report_claims.yaml`, {len(claims)} numbers; compared at the printed precision)\n\n"
              + R.md_table(["module", "ok", "rounding tie", "MISMATCH", "missing"], rows)
              + ("\n\nNot ok:\n\n" + R.md_table(["id", "source", "quoted", "value", "status", "note"],
                                                 [[r.id, r.source, r.quoted, f"{r.value:.6g}", r.status, r.note]
                                                  for r in bad.itertuples()]) if len(bad) else ""))
    if extras is not None:
        md += extras[0]
    else:
        md.append("*Module 12 extras (Tables 9-10, A4-A5, Figure 10): not generated — no experiment of "
                  f"{Path(a.extras_registry).name} has finished yet.*")
    (out / "report_tables.md").write_text("\n\n".join(m for m in md if m) + "\n")
    print("\n\n".join(m for m in md if m))

    if not a.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        from autoscale_rl.env import env_from_config
        from autoscale_rl.evaluation import evaluate_many
        from autoscale_rl.policies import make_baselines
        bv = evaluate_many(make_baselines(cfg), env_from_config(cfg), scen, cfg.training.val_seeds)
        base_val = summarize(bv.episodes).query("scenario == 'all'").set_index("policy")
        made = make_figures(cfg, root, out / "figures", S, specs, study, agents, presets, prs, base_val)
        made += extras[3] if extras is not None else []
        (out / "captions.md").write_text(captions_md(made))
        print(f"\n{len(made)} figures -> {out / 'figures'}")

    failed = (claims.status.isin(["MISMATCH", "missing"]).any()
              or con.verdict.str.startswith("DIFFERENT").any()
              or (extras is not None and not extras[4]))
    print(f"\nclaims: { {k: int(v) for k, v in claims.status.value_counts().items()} }; "
          f"consistency: { {k: int(v) for k, v in con.verdict.value_counts().items()} }; "
          f"extras: {'not run' if extras is None else ('rescoring ok' if extras[4] else 'RESCORING FAILED')}")
    if failed:
        print("CHECK FAILED: a quoted number, a module table or the extras rescoring does not match (Tables A2-A3, A5)")
        sys.exit(1)


if __name__ == "__main__":
    main()
