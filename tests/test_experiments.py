"""Tests for the Module 8 experiment runner (autoscale_rl/experiments.py, configs/experiments.yaml)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoscale_rl.config import config_from_dict, load_config, DEFAULT_CONFIG_YAML
from autoscale_rl.experiments import (
    DEFAULT_REGISTRY, ExperimentConflict, ExperimentSpec, baseline_policies, collect, fingerprint,
    is_done, load_registry, paired_difference, per_trace, prepare, run_baselines, run_experiments, run_seed,
    select, summarize_over_seeds,
)
from autoscale_rl.policies.baselines import fit_static_servers
from autoscale_rl.workloads import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def small_cfg():
    """Default config with a tiny test/validation set so runner tests take seconds."""
    raw = load_config(DEFAULT_CONFIG_YAML).to_dict()
    raw["evaluation"]["n_seeds"] = 2
    raw["training"]["val_seeds_per_scenario"] = 1
    raw["dqn"]["learning_starts"] = 64
    raw["dqn"]["batch_size"] = 16
    return config_from_dict(raw)


# --------------------------------------------------------------------------- spec / registry
def test_spec_defaults_resolve_from_config():
    cfg = load_config(DEFAULT_CONFIG_YAML)
    r = ExperimentSpec(id="x", agent="dqn").resolve(cfg)
    assert r.preset == cfg.env.reward_preset
    assert r.seeds == tuple(cfg.training.seeds)
    assert r.episodes == cfg.dqn.n_episodes
    assert r.eval_every == cfg.training.eval_every
    r = ExperimentSpec(id="y", agent="q_learning", seeds=(5,), episodes=7, eval_every=0).resolve(cfg)
    assert (r.seeds, r.episodes, r.eval_every, r.episodes) == ((5,), 7, 0, 7)
    assert ExperimentSpec(id="z", agent="q_learning").resolve(cfg).episodes == cfg.q_learning.n_episodes


@pytest.mark.parametrize("kw", [
    {"id": "Bad Id", "agent": "dqn"}, {"id": "_baselines", "agent": "dqn"}, {"id": "a", "agent": "sarsa"},
    {"id": "a", "agent": "dqn", "exclude_scenarios": ("burst",)},
    {"id": "a", "agent": "dqn", "exclude_scenarios": ("spike", "spike")},
    {"id": "a", "agent": "dqn", "exclude_scenarios": tuple(SCENARIOS)},
    {"id": "a", "agent": "dqn", "seeds": ()}, {"id": "a", "agent": "dqn", "seeds": (1, 1)},
    {"id": "a", "agent": "dqn", "seeds": (-1,)}, {"id": "a", "agent": "dqn", "episodes": 0},
    {"id": "a", "agent": "dqn", "eval_every": -1}, {"id": "a", "agent": "dqn", "preset": 3},
])
def test_spec_rejects_invalid(kw):
    with pytest.raises(ValueError):
        ExperimentSpec(**kw)


def test_spec_unknown_preset_rejected_at_resolve():
    with pytest.raises(ValueError, match="preset"):
        ExperimentSpec(id="a", agent="dqn", preset="nope").resolve(load_config(DEFAULT_CONFIG_YAML))


def test_spec_from_dict_round_trip_and_unknown_keys():
    s = ExperimentSpec.from_dict({"id": "a", "agent": "q_learning", "exclude_scenarios": ["peak", "spike"],
                                  "seeds": [0, 3]})
    assert s.exclude_scenarios == ("spike", "peak")          # canonical (SCENARIOS) order
    assert ExperimentSpec.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError, match="unknown keys"):
        ExperimentSpec.from_dict({"id": "a", "agent": "dqn", "lr": 0.1})
    with pytest.raises(ValueError, match="list"):
        ExperimentSpec.from_dict({"id": "a", "agent": "dqn", "exclude_scenarios": "spike"})


def test_default_registry_contents():
    specs = load_registry(DEFAULT_REGISTRY)
    cfg = load_config(DEFAULT_CONFIG_YAML)
    res = {k: v.resolve(cfg) for k, v in specs.items()}
    for agent in ("q_learning", "dqn"):
        main = res[f"{agent}_balanced"]
        assert main.exclude_scenarios == () and main.preset == "balanced"
        assert main.episodes == getattr(cfg, agent).n_episodes and main.seeds == (0, 1, 2)
        for held in ("spike", "peak"):
            h = res[f"{agent}_balanced_no_{held}"]
            assert h.exclude_scenarios == (held,) and h.agent == agent and h.preset == "balanced"
            assert h.episodes == main.episodes and h.seeds == main.seeds   # only the hold-out differs
    assert [s.id for s in select(specs, ["dqn_balanced"])] == ["dqn_balanced"]
    with pytest.raises(KeyError):
        select(specs, ["missing"])


def test_registry_rejects_duplicates_and_bad_shape(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("experiments:\n  - {id: a, agent: dqn}\n  - {id: a, agent: q_learning}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_registry(p)
    p.write_text("experiments: []\n")
    with pytest.raises(ValueError):
        load_registry(p)
    p.write_text("other: 1\nexperiments:\n  - {id: a, agent: dqn}\n")
    with pytest.raises(ValueError):
        load_registry(p)


# --------------------------------------------------------------------------- directories
def test_prepare_no_overwrite_and_resume(tmp_path, small_cfg):
    spec = ExperimentSpec(id="e1", agent="q_learning", episodes=5).resolve(small_cfg)
    d = prepare(spec, small_cfg, tmp_path)
    (d / "marker").write_text("x")
    prepare(spec, small_cfg, tmp_path)                                     # same spec: kept
    assert (d / "marker").exists()
    prepare(ExperimentSpec(id="e1", agent="q_learning", episodes=5, eval_every=1,
                           description="d").resolve(small_cfg), small_cfg, tmp_path)   # validation-only change
    assert (d / "marker").exists()
    other = ExperimentSpec(id="e1", agent="q_learning", episodes=6).resolve(small_cfg)
    with pytest.raises(ExperimentConflict):
        prepare(other, small_cfg, tmp_path)
    raw = small_cfg.to_dict()
    raw["q_learning"]["alpha"] = 0.2
    with pytest.raises(ExperimentConflict):
        prepare(spec, config_from_dict(raw), tmp_path)                     # config change also refused
    raw2 = small_cfg.to_dict()
    raw2["dqn"]["lr"] = 0.01
    prepare(spec, config_from_dict(raw2), tmp_path)                        # other agent's section: irrelevant
    prepare(other, small_cfg, tmp_path, force=True)
    assert not (d / "marker").exists()
    assert json.loads((d / "spec.json").read_text())["spec"]["episodes"] == 6


def test_fingerprint_contains_relevant_sections_only(small_cfg):
    fp = fingerprint(ExperimentSpec(id="a", agent="dqn").resolve(small_cfg), small_cfg)
    assert "dqn" in fp["config"] and "q_learning" not in fp["config"]
    assert {"env", "reward", "training", "evaluation"} <= set(fp["config"])


# --------------------------------------------------------------------------- runs
def test_held_out_scenario_never_trained_or_validated_but_tested(tmp_path, small_cfg):
    spec = ExperimentSpec(id="ho", agent="q_learning", exclude_scenarios=("spike",), seeds=(0,),
                          episodes=60, eval_every=30).resolve(small_cfg)
    prepare(spec, small_cfg, tmp_path)
    info = run_seed(spec, small_cfg, 0, tmp_path)
    sd = tmp_path / "ho" / "seed0"
    hist = pd.read_csv(sd / "history.csv")
    val = pd.read_csv(sd / "validation.csv")
    ep = pd.read_csv(sd / "episodes.csv")
    assert "spike" not in set(hist.scenario) and set(hist.scenario) == {"steady", "gradual", "peak", "low"}
    assert "spike" not in set(val.scenario)
    assert info["val_scenarios"] == ["steady", "gradual", "peak", "low"]
    assert set(ep.scenario) == set(SCENARIOS)                        # tested on every scenario
    assert ep.loc[ep.scenario == "spike", "held_out"].all() and not ep.loc[ep.scenario != "spike", "held_out"].any()
    assert (ep.policy == "ho").all() and (ep.exclude == "spike").all()
    assert len(ep) == len(SCENARIOS) * small_cfg.evaluation.n_seeds
    assert (sd / "done.json").exists() and (sd / "agent" / "agent.json").exists()
    assert len(list((sd / "traces").glob("*.csv"))) == len(SCENARIOS)


def _direct_run(cfg, agent_name, seed, episodes):
    """What scripts/train_q_learning.py / train_dqn.py do for one seed (Modules 6-7)."""
    from autoscale_rl.env import env_from_config
    from autoscale_rl.evaluation import evaluate
    from autoscale_rl.training import train
    env = env_from_config(cfg)
    if agent_name == "q_learning":
        from autoscale_rl.agents import QLearningAgent
        agent = QLearningAgent.for_env(env, cfg.q_learning, seed=seed)
    else:
        import torch
        torch.set_num_threads(1)
        from autoscale_rl.agents import DQNAgent
        agent = DQNAgent.for_env(env, cfg.dqn, seed=seed)
    res = train(agent, env, episodes, seed, eval_every=cfg.training.eval_every, val_seeds=cfg.training.val_seeds,
                val_scenarios=cfg.evaluation.scenarios)
    ev = evaluate(agent, env, cfg.evaluation.scenarios, cfg.evaluation.seeds)
    return res.history, ev.episodes


@pytest.mark.parametrize("agent,episodes", [("q_learning", 40), ("dqn", 4)])
def test_runner_reproduces_direct_training_and_evaluation(tmp_path, small_cfg, agent, episodes):
    if agent == "dqn":
        pytest.importorskip("torch")
    spec = ExperimentSpec(id=f"rep_{agent}", agent=agent, seeds=(1,), episodes=episodes).resolve(small_cfg)
    prepare(spec, small_cfg, tmp_path)
    run_seed(spec, small_cfg, 1, tmp_path, keep_traces=False)
    sd = tmp_path / spec.id / "seed1"
    hist_r = pd.read_csv(sd / "history.csv")
    ep_r = pd.read_csv(sd / "episodes.csv")
    hist_d, ep_d = _direct_run(small_cfg, agent, 1, episodes)
    cols = [c for c in hist_d.columns if c != "mean_abs_td"] + ["mean_abs_td"]
    pd.testing.assert_frame_equal(hist_r[cols].reset_index(drop=True), hist_d[cols].reset_index(drop=True),
                                  check_dtype=False, rtol=0, atol=1e-12)
    num = [c for c in ep_d.columns if c not in ("policy", "scenario")]
    pd.testing.assert_frame_equal(ep_r[num], ep_d[num], check_dtype=False, rtol=0, atol=1e-12)


def test_run_experiments_resume_collect_and_isolation(tmp_path, small_cfg):
    specs = [ExperimentSpec(id="a", agent="q_learning", seeds=(0, 1), episodes=10, eval_every=0),
             ExperimentSpec(id="b", agent="q_learning", seeds=(0,), episodes=10, exclude_scenarios=("peak",))]
    rep = run_experiments(specs, small_cfg, tmp_path, jobs=1, log=lambda *_: None)
    assert sorted(rep.trained) == [("a", 0), ("a", 1), ("b", 0)] and not rep.skipped
    a_done = (tmp_path / "a" / "seed0" / "done.json").stat().st_mtime_ns
    s = rep.results["a"]["summary"]
    assert set(s.policy) == {"a"} and (s.n_train_seeds == 2).all()
    assert len(rep.results["a"]["episodes"]) == 2 * len(SCENARIOS) * small_cfg.evaluation.n_seeds
    assert set(rep.results["b"]["episodes"].policy) == {"b"}
    rep2 = run_experiments(specs, small_cfg, tmp_path, jobs=1, log=lambda *_: None)
    assert not rep2.trained and len(rep2.skipped) == 3
    assert (tmp_path / "a" / "seed0" / "done.json").stat().st_mtime_ns == a_done
    pd.testing.assert_frame_equal(rep.results["a"]["summary"], rep2.results["a"]["summary"])
    # an incomplete seed (no done.json) is redone
    (tmp_path / "a" / "seed1" / "done.json").unlink()
    assert not is_done(tmp_path, "a", 1)
    rep3 = run_experiments(specs[:1], small_cfg, tmp_path, jobs=1, baselines=False, log=lambda *_: None)
    assert rep3.trained == [("a", 1)]
    pd.testing.assert_frame_equal(rep.results["a"]["episodes"], rep3.results["a"]["episodes"])
    base = pd.read_csv(tmp_path / "_baselines" / "episodes.csv")
    assert {"threshold", "static_p95", "static_p95_pooled", "static_p95_no_peak"} <= set(base.policy)
    with pytest.raises(RuntimeError, match="not finished"):
        collect(ExperimentSpec(id="a", agent="q_learning", seeds=(0, 7), episodes=10,
                               eval_every=0).resolve(small_cfg), tmp_path)


def test_parallel_jobs_match_serial(tmp_path, small_cfg):
    spec = [ExperimentSpec(id="p", agent="q_learning", seeds=(0, 1), episodes=8, eval_every=0)]
    r1 = run_experiments(spec, small_cfg, tmp_path / "serial", jobs=1, baselines=False, log=lambda *_: None)
    r2 = run_experiments(spec, small_cfg, tmp_path / "par", jobs=2, baselines=False, log=lambda *_: None)
    pd.testing.assert_frame_equal(r1.results["p"]["episodes"], r2.results["p"]["episodes"])


# --------------------------------------------------------------------------- baselines / stats
def test_pooled_static_baselines_never_fit_on_held_out(small_cfg):
    pols = baseline_policies(small_cfg, [("spike",), ("peak",), ()])
    b, cl, wl = small_cfg.baselines, small_cfg.cluster, small_cfg.workload
    assert set(pols) == {"threshold", "static_p95", "static_max", "random", "static_p95_pooled",
                         "static_p95_no_spike", "static_p95_no_peak"}
    no_spike = [s for s in SCENARIOS if s != "spike"]
    assert pols["static_p95_no_spike"].sizes == fit_static_servers(b.static_quantile, no_spike, b.static_fit_seeds,
                                                                   cluster=cl, workload=wl)
    assert pols["static_p95_pooled"].sizes == fit_static_servers(b.static_quantile, SCENARIOS, b.static_fit_seeds,
                                                                 cluster=cl, workload=wl)
    assert isinstance(pols["static_p95"].sizes, dict)                        # Module 5 per-scenario plan kept


def test_run_baselines_writes_all_policies(tmp_path, small_cfg):
    ep = run_baselines(small_cfg, tmp_path, [("spike",)], keep_traces=False)
    assert set(ep.policy) >= {"threshold", "static_p95_no_spike"}
    assert len(ep) == 6 * len(SCENARIOS) * small_cfg.evaluation.n_seeds
    assert (tmp_path / "_baselines" / "summary.csv").exists()


def test_paired_difference_hand_example():
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    b = pd.Series([0.0, 2.0, 1.0, 5.0, 2.0])         # d = 1, 0, 2, -1, 3 -> mean 1, sd 1.5811
    r = paired_difference(a, b)
    half = 2.776 * np.std([1, 0, 2, -1, 3], ddof=1) / np.sqrt(5)
    assert r["mean"] == pytest.approx(1.0) and r["hi"] - r["mean"] == pytest.approx(half)
    assert r["median"] == pytest.approx(1.0)
    assert r["wins"] == 3 and r["losses"] == 1 and r["n"] == 5     # the 0 is a tie
    with pytest.raises(ValueError):
        paired_difference(a[:1], b[:1])


def test_summarize_over_seeds_protocol():
    ep = pd.DataFrame({"policy": "p", "scenario": ["s1", "s1", "s2", "s2"] * 2, "workload_seed": [1, 2, 1, 2] * 2,
                       "train_seed": [0] * 4 + [1] * 4, "sla_pct": [1, 3, 5, 7, 2, 4, 6, 8.0]})
    s = summarize_over_seeds(ep, metrics=["sla_pct"]).set_index("scenario")
    assert s.loc["s1", "sla_pct_mean"] == pytest.approx(2.5)               # seed means 2 and 3
    assert s.loc["s1", "sla_pct_std"] == pytest.approx(np.std([2, 3], ddof=1))
    assert s.loc["all", "sla_pct_mean"] == pytest.approx(4.5) and s.loc["all", "episodes"] == 8
    pt = per_trace(ep, "sla_pct")
    assert pt.loc[("s1", 1), "p"] == pytest.approx(1.5)


def test_import_is_light():
    code = ("import sys; import autoscale_rl.experiments as e; e.load_registry(); "
            "print('torch' in sys.modules, 'gymnasium' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
