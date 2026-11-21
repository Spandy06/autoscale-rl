"""Tests for Module 12 extras: extra reward presets (cost_leaning, balanced_chg), the config overlay
(``extends``), the generalised preset guard, the extras registry, exact rescoring of logged episodes,
``run_experiments.py --no-baselines`` / fingerprint status, the report-script extras tables and the
rollout-figure hour axis."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from autoscale_rl import extras as X
from autoscale_rl.config import DEFAULT_CONFIG_YAML, config_from_dict, load_config, read_config_dict
from autoscale_rl.env_config import EnvConfig
from autoscale_rl.experiments import (DEFAULT_REGISTRY, fingerprint, fingerprint_status, load_registry, prepare,
                                      run_experiments)
from autoscale_rl.reward import (EXTRA_PRESETS, KNOWN_PRESETS, REWARD_PRESETS, RewardConfig, RewardSettings,
                                 reward_preset)
from autoscale_rl.reward_study import check_preset_consistency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
EXTRAS_YAML = ROOT / "configs" / "extras.yaml"
EXTRAS_REGISTRY = ROOT / "configs" / "experiments_extras.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT_CONFIG_YAML)


@pytest.fixture(scope="module")
def ecfg():
    return load_config(EXTRAS_YAML)


@pytest.fixture(scope="module")
def small_cfg():
    raw = load_config(DEFAULT_CONFIG_YAML).to_dict()
    raw["evaluation"]["n_seeds"] = 2
    raw["training"]["val_seeds_per_scenario"] = 1
    raw["dqn"]["learning_starts"] = 64
    raw["dqn"]["batch_size"] = 16
    return config_from_dict(raw)


# --------------------------------------------------------------------------- presets
def test_extra_presets_weights_and_separation():
    cl, ch = EXTRA_PRESETS["cost_leaning"], EXTRA_PRESETS["balanced_chg"]
    assert (cl.w_cost, cl.w_sla, cl.w_over, cl.w_chg, cl.w_drop) == (1.0, 0.5, 0.1, 0.05, 0.5)
    assert ch == RewardConfig(w_chg=0.2) and REWARD_PRESETS["balanced"] == RewardConfig()
    assert set(EXTRA_PRESETS).isdisjoint(REWARD_PRESETS)
    assert sorted(REWARD_PRESETS) == ["balanced", "cost_focused", "sla_focused"]     # study presets unchanged
    assert KNOWN_PRESETS == {**REWARD_PRESETS, **EXTRA_PRESETS}
    assert reward_preset("cost_leaning") is EXTRA_PRESETS["cost_leaning"]
    with pytest.raises(ValueError, match="unknown reward preset"):
        reward_preset("nope")


def test_env_accepts_extra_presets(ecfg):
    from autoscale_rl.env import env_from_config
    assert EnvConfig(reward_preset="balanced_chg").reward_preset == "balanced_chg"
    with pytest.raises(ValueError):
        EnvConfig(reward_preset="nope")
    env = env_from_config(ecfg, reward_preset_name="cost_leaning")
    assert env.reward_cfg == EXTRA_PRESETS["cost_leaning"]


# --------------------------------------------------------------------------- config overlay
def test_extras_yaml_is_default_plus_two_presets(cfg, ecfg):
    a, b = cfg.to_dict(), ecfg.to_dict()
    assert {k: v for k, v in a.items() if k != "reward"} == {k: v for k, v in b.items() if k != "reward"}
    assert b["reward"]["default_preset"] == a["reward"]["default_preset"]
    assert set(b["reward"]["presets"]) == set(a["reward"]["presets"]) | set(EXTRA_PRESETS)
    for k, v in a["reward"]["presets"].items():
        assert b["reward"]["presets"][k] == v
    assert X.same_setup_except_presets(cfg, ecfg) == []
    # default.yaml itself carries no extra preset (its reward section is in every registry fingerprint)
    assert set(cfg.reward.presets) == set(REWARD_PRESETS)


def test_extends_merge_chain_and_errors(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"seed": 3, "cluster": {"max_servers": 12},
                                                     "training": {"seeds": [0, 1]}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"extends": "a.yaml", "cluster": {"min_servers": 2}}))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"extends": "b.yaml", "training": {"seeds": [5]}}))
    raw = read_config_dict(tmp_path / "c.yaml")
    assert raw["seed"] == 3 and raw["cluster"] == {"max_servers": 12, "min_servers": 2}
    assert raw["training"]["seeds"] == [5] and "extends" not in raw            # lists replace, mappings merge
    c = load_config(tmp_path / "c.yaml")
    assert c.cluster.max_servers == 12 and c.cluster.min_servers == 2
    (tmp_path / "x.yaml").write_text("extends: y.yaml\n")
    (tmp_path / "y.yaml").write_text("extends: x.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "x.yaml")
    (tmp_path / "z.yaml").write_text("extends: 3\n")
    with pytest.raises(ValueError, match="extends"):
        load_config(tmp_path / "z.yaml")
    (tmp_path / "u.yaml").write_text("extends: a.yaml\nbogus: {}\n")
    with pytest.raises(ValueError, match="Unknown top-level"):
        load_config(tmp_path / "u.yaml")


# --------------------------------------------------------------------------- preset guard
def _with_presets(cfg, presets):
    raw = cfg.to_dict()
    raw["reward"]["presets"] = presets
    return config_from_dict(raw)


def test_preset_guard(cfg, ecfg):
    check_preset_consistency(cfg)            # Module 9 behaviour for default.yaml
    check_preset_consistency(ecfg)           # extras allowed when equal to the code definition
    p = ecfg.to_dict()["reward"]["presets"]
    bad = {**p, "cost_leaning": {**p["cost_leaning"], "w_sla": 0.6}}
    with pytest.raises(ValueError, match="cost_leaning"):
        check_preset_consistency(_with_presets(cfg, bad))
    with pytest.raises(ValueError, match="mystery"):
        check_preset_consistency(_with_presets(cfg, {**p, "mystery": {"w_sla": 2.0, "w_drop": 2.0}}))
    missing = {k: v for k, v in p.items() if k != "sla_focused"}
    with pytest.raises(ValueError, match="sla_focused"):
        check_preset_consistency(_with_presets(cfg, missing))
    changed_study = {**p, "balanced": {**p["balanced"], "w_chg": 0.2}}
    with pytest.raises(ValueError, match="balanced"):
        check_preset_consistency(_with_presets(cfg, changed_study))


# --------------------------------------------------------------------------- registry and fingerprints
def test_extras_registry(cfg, ecfg):
    ext, main = load_registry(EXTRAS_REGISTRY), load_registry(DEFAULT_REGISTRY)
    assert set(ext) == {"q_learning_cost_leaning", "dqn_cost_leaning", "q_learning_balanced_chg", "dqn_balanced_chg"}
    assert set(ext).isdisjoint(main)
    for s in ext.values():
        r = s.resolve(ecfg)
        twin = main[f"{s.agent}_balanced"].resolve(cfg)
        assert (r.seeds, r.episodes, r.exclude_scenarios) == (twin.seeds, twin.episodes, ())
        assert r.preset in EXTRA_PRESETS
        with pytest.raises(ValueError, match="not in reward.presets"):
            s.resolve(cfg)                   # the extras can never run with default.yaml by mistake
    # the main registry is untouched by the overlay: same fingerprint as before only under default.yaml
    for s in main.values():
        assert fingerprint(s.resolve(cfg), cfg) != fingerprint(s.resolve(ecfg), ecfg)


def test_fingerprint_status(tmp_path, small_cfg):
    spec = load_registry(DEFAULT_REGISTRY)["q_learning_balanced"].resolve(small_cfg)
    assert fingerprint_status(spec, small_cfg, tmp_path) == "new"
    prepare(spec, small_cfg, tmp_path)
    assert fingerprint_status(spec, small_cfg, tmp_path) == "same"
    raw = small_cfg.to_dict()
    raw["reward"]["presets"]["cost_leaning"] = EXTRA_PRESETS["cost_leaning"].to_dict()
    assert fingerprint_status(spec, config_from_dict(raw), tmp_path) == "CHANGED"


def test_runner_cli_list_and_no_baselines(tmp_path, small_cfg):
    """Run one tiny extras experiment through the CLI with --no-baselines: _baselines/ is left byte-identical and
    --list reports done=1/1 and spec=same; the existing experiment keeps spec=same under its own config."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(small_cfg.to_dict(), sort_keys=False))
    ext_path = tmp_path / "ext.yaml"
    ext_path.write_text(yaml.safe_dump({"extends": "cfg.yaml", "reward": {"presets": {
        k: v.to_dict() for k, v in EXTRA_PRESETS.items()}}}))
    root = tmp_path / "exp"
    main_reg = tmp_path / "main.yaml"
    main_reg.write_text("experiments:\n  - {id: q_learning_balanced, agent: q_learning, preset: balanced, seeds: [0], "
                        "episodes: 3}\n")
    run_experiments(list(load_registry(main_reg).values()), small_cfg, root, log=lambda *_: None)
    before = {p: p.read_bytes() for p in (root / "_baselines").rglob("*") if p.is_file()}
    main_before = {p: p.read_bytes() for p in (root / "q_learning_balanced").rglob("*") if p.is_file()}
    ext_reg = tmp_path / "ext_reg.yaml"
    ext_reg.write_text("experiments:\n  - {id: q_learning_balanced_chg, agent: q_learning, preset: balanced_chg, "
                       "seeds: [0], episodes: 3}\n")
    script = str(ROOT / "scripts" / "run_experiments.py")
    common = ["--config", str(ext_path), "--registry", str(ext_reg), "--root", str(root)]
    r = subprocess.run([sys.executable, script, *common, "--no-baselines", "--jobs", "1"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    after = {p: p.read_bytes() for p in (root / "_baselines").rglob("*") if p.is_file()}
    assert after == before
    assert {p: p.read_bytes() for p in (root / "q_learning_balanced").rglob("*") if p.is_file()} == main_before
    ep = pd.read_csv(root / "q_learning_balanced_chg" / "episodes.csv")
    assert (ep.preset == "balanced_chg").all()
    chk = X.rescore_check(ep, small_cfg.cluster.max_servers)
    assert chk.ok.all() and any("balanced_chg" in c for c in chk.check)
    out = subprocess.run([sys.executable, script, *common, "--list"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "done=1/1 spec=same" in out
    out = subprocess.run([sys.executable, script, "--config", str(cfg_path), "--registry", str(main_reg), "--root",
                          str(root), "--list"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "done=1/1 spec=same" in out
    out = subprocess.run([sys.executable, script, "--config", str(ext_path), "--registry", str(main_reg), "--root",
                          str(root), "--list"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "spec=CHANGED" in out             # why the extras must not be added to the main config


# --------------------------------------------------------------------------- rescoring
@pytest.fixture(scope="module")
def rollouts(cfg):
    """Real rollouts of three baselines on 2 traces per scenario, scored by the harness under every known preset."""
    from autoscale_rl.env import env_from_config
    from autoscale_rl.evaluation import evaluate_many
    from autoscale_rl.policies import make_baselines
    pols = {k: v for k, v in make_baselines(cfg).items() if k in ("threshold", "random", "static_max")}
    ev = evaluate_many(pols, env_from_config(cfg), cfg.evaluation.scenarios, cfg.evaluation.seeds[:2],
                       presets=KNOWN_PRESETS)
    return ev.episodes


def test_rescore_equals_harness_returns(rollouts, cfg):
    n = cfg.cluster.max_servers
    assert (X.drop_sum(rollouts, n) > -1e-9).all()
    for name, w in KNOWN_PRESETS.items():
        err = (X.rescore(rollouts, w, n) - rollouts[f"return_{name}"]).abs().max()
        assert err < X.RESCORE_TOL, (name, err)
    odd = RewardConfig(w_cost=0.7, w_sla=2.5, w_over=0.3, w_chg=0.4, w_drop=1.5)
    from autoscale_rl.env import env_from_config
    from autoscale_rl.evaluation import evaluate
    from autoscale_rl.policies import make_baselines
    ev = evaluate(make_baselines(cfg)["random"], env_from_config(cfg), ["spike"], cfg.evaluation.seeds[:2],
                  presets={**REWARD_PRESETS, "odd": odd})
    assert (X.rescore(ev.episodes, odd, n) - ev.episodes["return_odd"]).abs().max() < X.RESCORE_TOL


def test_add_returns_and_check(rollouts, cfg):
    n = cfg.cluster.max_servers
    stored = rollouts.drop(columns=[f"return_{k}" for k in EXTRA_PRESETS])
    out = X.add_returns(stored, EXTRA_PRESETS, n)
    for k in EXTRA_PRESETS:
        assert np.allclose(out[f"return_{k}"], rollouts[f"return_{k}"], atol=1e-9)
    assert list(X.add_returns(out, EXTRA_PRESETS, n).columns) == list(out.columns)       # idempotent
    chk = X.rescore_check(stored, n)
    assert set(chk.check) == {"return_cost_focused (stored) vs rescored", "return_sla_focused (stored) vs rescored"}
    assert chk.ok.all()
    broken = stored.assign(return_sla_focused=stored.return_sla_focused + 0.01)
    assert not X.rescore_check(broken, n).ok.all()
    with pytest.raises(ValueError, match="lack the columns"):
        X.rescore(stored.drop(columns=["futile_requests"]), EXTRA_PRESETS["cost_leaning"], n)


def test_change_penalty_cost_is_per_requested_action(rollouts, cfg):
    """balanced_chg - balanced = -(0.2 - 0.05) x (non-hold actions): the only difference between the two."""
    d = rollouts.return_balanced_chg - rollouts.return_balanced
    assert np.allclose(d, -0.15 * (rollouts.scaling_actions + rollouts.futile_requests), atol=1e-9)


def test_paired_metrics_and_setup_diff(rollouts, cfg, ecfg):
    pm = X.paired_metrics(rollouts, "static_max", "threshold", ["mean_servers", "scaling_actions"])
    assert list(pm.metric) == ["mean_servers", "scaling_actions"]
    assert pm.set_index("metric").loc["mean_servers", "mean"] > 0 > pm.set_index("metric").loc["scaling_actions", "mean"]
    raw = ecfg.to_dict()
    raw["training"]["seeds"] = [0]
    assert X.same_setup_except_presets(cfg, config_from_dict(raw)) == ["training"]


def test_import_is_light():
    code = "import sys, autoscale_rl.extras; print('torch' in sys.modules, 'gymnasium' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.split() == ["False", "False"], r.stderr


# --------------------------------------------------------------------------- figures
def test_rollout_hour_axis_every_three_hours(tmp_path, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import train_q_learning as tq
    fig, ax = plt.subplots()
    ax.plot(np.arange(288) * 5 / 60, np.zeros(288))
    tq.hour_axis(ax)
    assert list(ax.get_xticks()) == list(range(0, 25, 3)) and ax.get_xlim() == (0.0, 24.0)
    plt.close(fig)


# --------------------------------------------------------------------------- report script, end to end
def test_make_report_figures_with_extras(tmp_path, small_cfg):
    """Tiny registry + tiny extras registry: Tables 1-8/A1-A3 identical with and without the extras, Tables 9-10,
    A4-A5 and Figure 10 generated, rescoring check ok, claims on extras columns checkable."""
    lines = ["experiments:"]
    for agent, eps in (("q_learning", 4), ("dqn", 2)):
        for p in ("cost_focused", "balanced", "sla_focused"):
            lines.append(f"  - {{id: {agent}_{p}, agent: {agent}, preset: {p}, seeds: [0, 1], episodes: {eps}, eval_every: 1}}")
    reg = tmp_path / "reg.yaml"
    reg.write_text("\n".join(lines) + "\n")
    ext_lines = ["experiments:"]
    for agent, eps in (("q_learning", 4), ("dqn", 2)):
        for p in ("cost_leaning", "balanced_chg"):
            ext_lines.append(f"  - {{id: {agent}_{p}, agent: {agent}, preset: {p}, seeds: [0, 1], episodes: {eps}, "
                             "eval_every: 1}")
    ereg = tmp_path / "ereg.yaml"
    ereg.write_text("\n".join(ext_lines) + "\n")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(small_cfg.to_dict(), sort_keys=False))
    ext_path = tmp_path / "ext.yaml"
    ext_path.write_text(yaml.safe_dump({"extends": "cfg.yaml", "reward": {"presets": {
        k: v.to_dict() for k, v in EXTRA_PRESETS.items()}}}))
    small_ext = load_config(ext_path)
    root, out = tmp_path / "exp", tmp_path / "out"
    run_experiments(list(load_registry(reg).values()), small_cfg, root, log=lambda *_: None)
    claims = tmp_path / "claims.yaml"
    claims.write_text(yaml.safe_dump({"claims": [
        {"id": "x", "source": "test", "quoted": "0", "summary": {"policy": "static_max", "metric": "scaling_actions"}}]}))
    script = str(ROOT / "scripts" / "make_report_figures.py")
    common = ["--config", str(cfg_path), "--registry", str(reg), "--root", str(root), "--claims", str(claims),
              "--tables", str(tmp_path / "none"), "--extras-config", str(ext_path), "--extras-registry", str(ereg)]
    r = subprocess.run([sys.executable, script, *common, "--out", str(out / "a"), "--no-plots"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr
    md_without = (out / "a" / "report_tables.md").read_text()
    assert "extras: not run" in r.stdout and "**Table 9 " not in md_without
    run_experiments(list(load_registry(ereg).values()), small_ext, root, baselines=False, log=lambda *_: None)
    q = pd.read_csv(root / "q_learning_balanced_chg" / "summary.csv").set_index("scenario").loc["all"]
    claims.write_text(yaml.safe_dump({"claims": [
        {"id": "x", "source": "test", "quoted": f"{q.return_env_mean:.1f}",
         "summary": {"policy": "q_learning_balanced_chg", "metric": "return_balanced_chg"}}]}))
    r = subprocess.run([sys.executable, script, *common, "--out", str(out / "b")], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr
    assert "extras: rescoring ok" in r.stdout
    md = (out / "b" / "report_tables.md").read_text()
    assert md.startswith(md_without.split("*Module 12 extras")[0].split("**Table A3 ")[0])   # Tables 1-8, A1-A2 identical
    for t in ("**Table 9 ", "**Table 10 ", "**Table A4 ", "**Table A5 "):
        assert t in md, t
    assert (out / "b" / "figures" / "fig10_extras.png").stat().st_size > 10_000
    assert "fig10_extras.png" in (out / "b" / "captions.md").read_text()
    assert (pd.read_csv(out / "b" / "tables" / "extras_rescore_check.csv").ok).all()
    assert (pd.read_csv(out / "b" / "tables" / "claims_check.csv").status == "ok").all()
    pair = pd.read_csv(out / "b" / "tables" / "extras_change_penalty_paired.csv")
    assert set(pair.agent) == {"q_learning", "dqn"} and set(pair.b) == {"q_learning_balanced", "dqn_balanced"}
    # a config that differs in more than the presets is refused
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"extends": "ext.yaml", "training": {"seeds": [7]}}))
    r = subprocess.run([sys.executable, script, *[c if c != str(ext_path) else str(bad) for c in common], "--out",
                        str(out / "c"), "--no-plots"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "differs" in (r.stdout + r.stderr)
