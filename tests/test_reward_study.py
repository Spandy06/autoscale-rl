"""Tests for the Module 9 reward-design study (autoscale_rl/reward_study.py, registry entries,
scripts/report_reward_study.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoscale_rl.config import DEFAULT_CONFIG_YAML, config_from_dict, load_config
from autoscale_rl.experiments import DEFAULT_REGISTRY, ExperimentSpec, load_registry, run_experiments
from autoscale_rl.reward import REWARD_PRESETS
from autoscale_rl.reward_study import (check_preset_consistency, complete_agents, cross_scores, diagonal_check,
                                       exchange_rate_table, preset_order, return_env_gap, study_specs)
from autoscale_rl.workloads import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ["cost_focused", "balanced", "sla_focused"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_YAML)


@pytest.fixture(scope="module")
def small_cfg():
    raw = load_config(DEFAULT_CONFIG_YAML).to_dict()
    raw["evaluation"]["n_seeds"] = 2
    raw["training"]["val_seeds_per_scenario"] = 1
    raw["dqn"]["learning_starts"] = 64
    raw["dqn"]["batch_size"] = 16
    return config_from_dict(raw)


# --------------------------------------------------------------------------- registry / presets
def test_preset_order_and_exchange_rates(cfg):
    assert preset_order(cfg) == PRESETS
    ex = exchange_rate_table(cfg).set_index("preset")
    assert ex["server_steps_per_sla_step"].tolist() == pytest.approx([5.0, 20.0, 80.0])
    assert (ex["w_sla"] == ex["w_drop"]).all()                                  # one factor: lambda
    assert ex[["w_cost", "w_over", "w_chg"]].nunique().eq(1).all()             # efficiency weights fixed


def test_registry_reward_study_is_one_factor(cfg):
    specs = load_registry(DEFAULT_REGISTRY)
    study = study_specs(specs, cfg)
    assert set(study) == {(a, p) for a in ("q_learning", "dqn") for p in PRESETS}
    assert complete_agents(study, PRESETS) == ["q_learning", "dqn"]
    for agent in ("q_learning", "dqn"):
        rs = [study[(agent, p)] for p in PRESETS]
        assert {r.id for r in rs} == {f"{agent}_{p}" for p in PRESETS}
        assert len({(r.seeds, r.episodes, r.eval_every, r.exclude_scenarios) for r in rs}) == 1
        assert rs[0].seeds == (0, 1, 2) and rs[0].episodes == getattr(cfg, agent).n_episodes
    # the Module 8 entries are unchanged (the balanced pair is reused, not redefined)
    assert specs["q_learning_balanced"].to_dict() == ExperimentSpec(
        id="q_learning_balanced", agent="q_learning", preset="balanced",
        description="Q-Learning, all scenarios (Module 6 main agent)").to_dict()
    assert specs["dqn_balanced"].eval_every == 50 and specs["dqn_balanced"].preset == "balanced"
    assert len(specs) == 10


def test_study_specs_rejects_duplicates_and_non_one_factor(cfg):
    base = {"a": ExperimentSpec(id="a", agent="dqn", preset="balanced"),
            "b": ExperimentSpec(id="b", agent="dqn", preset="balanced", seeds=(0, 1, 2))}
    with pytest.raises(ValueError, match="two in-distribution"):
        study_specs(base, cfg)
    mixed = {"a": ExperimentSpec(id="a", agent="dqn", preset="balanced"),
             "b": ExperimentSpec(id="b", agent="dqn", preset="sla_focused", episodes=10)}
    with pytest.raises(ValueError, match="only the preset"):
        study_specs(mixed, cfg)
    held = {"h": ExperimentSpec(id="h", agent="dqn", preset="balanced", exclude_scenarios=("spike",))}
    assert study_specs(held, cfg) == {}                                          # hold-outs are not in the study


def test_preset_consistency_guard(cfg):
    check_preset_consistency(cfg)                                               # YAML == code presets
    raw = cfg.to_dict()
    raw["reward"]["presets"]["sla_focused"]["w_sla"] = 5.0
    with pytest.raises(ValueError, match="sla_focused"):
        check_preset_consistency(config_from_dict(raw))


# --------------------------------------------------------------------------- statistics on synthetic data
def _synthetic(own_bonus: dict[str, float]):
    """Episodes of one agent trained under 3 presets; return_<B> = base + own_bonus[B] if trained under B."""
    rng = np.random.default_rng(0)
    rows = []
    for t in PRESETS:
        for seed in (0, 1, 2):
            for sc in SCENARIOS:
                for k in range(4):
                    row = {"policy": f"x_{t}", "agent": "x", "preset": t, "train_seed": seed, "scenario": sc,
                           "workload_seed": k}
                    for b in PRESETS:
                        row[f"return_{b}"] = -100.0 - k + (own_bonus[b] if t == b else 0.0) + rng.normal(0, 0.01)
                    row["return_env"] = row[f"return_{t}"]
                    rows.append(row)
    ep = pd.DataFrame(rows)
    study = {("x", t): ExperimentSpec(id=f"x_{t}", agent="q_learning", preset=t).resolve(load_config(DEFAULT_CONFIG_YAML))
             for t in PRESETS}
    return ep, study


def test_cross_scores_and_diagonal_verdicts():
    ep, study = _synthetic({"cost_focused": 5.0, "balanced": 0.0, "sla_focused": -5.0})
    cs = cross_scores(ep, study, PRESETS).set_index("trained")
    assert cs.loc["cost_focused", "cost_focused_mean"] == pytest.approx(-96.5, abs=0.01)
    assert cs.loc["balanced", "cost_focused_mean"] == pytest.approx(-101.5, abs=0.01)
    assert (cs["n_seeds"] == 3).all()
    d = diagonal_check(ep, study, PRESETS, agents=["x"])
    v = d.groupby("scored")["verdict"].first()
    assert v["cost_focused"] == "best"            # own training +5
    assert v["balanced"] in ("best", "tie")       # equal up to noise
    assert v["sla_focused"] == "exception"         # own training -5, significant
    row = d[(d.scored == "cost_focused") & (d.other_trained == "balanced")].iloc[0]
    assert row["mean"] == pytest.approx(5.0, abs=0.05) and row["wins"] == row["n"] == len(SCENARIOS) * 4


def test_return_env_gap():
    ep, _ = _synthetic({p: 0.0 for p in PRESETS})
    assert return_env_gap(ep) == 0.0
    ep.loc[0, "return_env"] += 1.0
    assert return_env_gap(ep) == pytest.approx(1.0)


# --------------------------------------------------------------------------- integration (tiny runs)
def test_runner_trains_under_the_requested_preset(tmp_path, small_cfg):
    """return_env (the reward the agent was trained on) equals return_<its preset> on every test episode,
    and the training preset changes what is learned."""
    specs = [ExperimentSpec(id=f"q_{p}", agent="q_learning", preset=p, seeds=(0,), episodes=20, eval_every=0)
             for p in PRESETS]
    rep = run_experiments(specs, small_cfg, tmp_path, baselines=False, log=lambda *_: None)
    ep = pd.concat([r["episodes"] for r in rep.results.values()], ignore_index=True)
    assert return_env_gap(ep) < 1e-9
    assert set(ep.preset) == set(PRESETS)
    h = {p: pd.read_csv(tmp_path / f"q_{p}" / "seed0" / "history.csv") for p in PRESETS}
    # same seed and trace sequence, different reward -> different training returns
    assert h["cost_focused"]["workload_seed"].tolist() == h["sla_focused"]["workload_seed"].tolist()
    assert not np.allclose(h["cost_focused"]["return"], h["sla_focused"]["return"])


def test_report_script_end_to_end(tmp_path, small_cfg):
    """Tiny registry (both agents x 3 presets x 2 seeds), run, then the report script: tables and figures."""
    reg = tmp_path / "reg.yaml"
    lines = ["experiments:"]
    for agent, eps in (("q_learning", 6), ("dqn", 2)):
        for p in PRESETS:
            lines.append(f"  - {{id: {agent}_{p}, agent: {agent}, preset: {p}, seeds: [0, 1], episodes: {eps}, "
                         f"eval_every: 1}}")
    reg.write_text("\n".join(lines) + "\n")
    cfg_path = tmp_path / "cfg.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(small_cfg.to_dict(), sort_keys=False))
    root, out = tmp_path / "exp", tmp_path / "out"
    run_experiments(list(load_registry(reg).values()), small_cfg, root, log=lambda *_: None)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "report_reward_study.py"), "--config", str(cfg_path),
                        "--registry", str(reg), "--root", str(root), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = (out / "tables" / "reward_tables.md").read_text()
    for n in range(1, 8):
        assert f"**Table 9.{n} " in md
    for f in ("reward_frontier.png", "reward_rollout_peak.png", "reward_curves.png"):
        assert (out / "figures" / f).stat().st_size > 10_000
    diag = pd.read_csv(out / "tables" / "reward_diagonal.csv")
    assert len(diag) == 2 * 3 * 2 and set(diag.verdict) <= {"best", "tie", "exception"}
    vs = pd.read_csv(out / "tables" / "reward_vs_baselines.csv")
    assert set(vs.vs) == {"threshold", "static_p95_pooled"} and len(vs) == 3 * 2 * 2


def test_reference_allocations(small_cfg):
    from autoscale_rl.reward_study import reference_allocations
    ref = reference_allocations(small_cfg, scenarios=["steady", "low"], seeds=[2**30])
    g = ref.set_index(["policy", "scenario"])
    for sc in ("steady", "low"):
        o = g.loc[("oracle", sc)]
        assert o.sla_pct == 0 and o.dropped_pct == 0                       # feasibility (Module 3)
        assert o.return_cost_focused == pytest.approx(o.return_sla_focused)   # no SLA/drop term -> preset-free
        assert g.loc[("static_min", sc), "mean_servers"] == small_cfg.cluster.min_servers
        assert g.loc[("lag1", sc), "mean_servers"] == pytest.approx(o.mean_servers, abs=0.1)
    # the cost_focused degeneracy found in Module 9: on steady, one server beats the oracle under cost_focused
    assert g.loc[("static_min", "steady"), "return_cost_focused"] > g.loc[("oracle", "steady"), "return_cost_focused"]
    assert g.loc[("static_min", "steady"), "return_balanced"] < g.loc[("oracle", "steady"), "return_balanced"]


def test_subset_run_keeps_baselines_of_other_holdouts(tmp_path, small_cfg):
    """Module 9 fix: running a subset (--only) must not drop static_p95_no_<x> from _baselines."""
    spec = [ExperimentSpec(id="c", agent="q_learning", preset="cost_focused", seeds=(0,), episodes=2, eval_every=0)]
    run_experiments(spec, small_cfg, tmp_path, keep_traces=False, log=lambda *_: None,
                    baseline_holdouts=[("spike",), ("peak",), ()])
    pols = set(pd.read_csv(tmp_path / "_baselines" / "episodes.csv").policy)
    assert {"static_p95_no_spike", "static_p95_no_peak", "threshold", "static_p95_pooled"} <= pols
    run_experiments(spec, small_cfg, tmp_path / "old", keep_traces=False, log=lambda *_: None)   # default unchanged
    assert not any(p.startswith("static_p95_no_") for p in pd.read_csv(tmp_path / "old" / "_baselines" / "episodes.csv").policy)


def test_run_experiments_cli_passes_registry_holdouts():
    src = (ROOT / "scripts" / "run_experiments.py").read_text()
    assert "baseline_holdouts=holdouts" in src and "registry.values()" in src


def test_import_is_light():
    code = ("import sys; import autoscale_rl.reward_study as r; "
            "print('torch' in sys.modules, 'gymnasium' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_code_presets_are_the_registry_presets():
    assert sorted(REWARD_PRESETS) == sorted(PRESETS)
