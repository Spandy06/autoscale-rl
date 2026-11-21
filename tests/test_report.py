"""Tests for Module 10: consolidated report tables, consistency / quoted-number checks
(autoscale_rl/report.py, configs/report_claims.yaml, scripts/make_report_figures.py) and the Figure 9.1 label fix."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from autoscale_rl import report as R
from autoscale_rl.config import DEFAULT_CONFIG_YAML, config_from_dict, load_config
from autoscale_rl.experiments import (DEFAULT_REGISTRY, baseline_policies, load_registry, run_experiments,
                                      summarize_over_seeds)
from autoscale_rl.evaluation import summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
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


def _episodes():
    """Synthetic test episodes: two agents x 2 training seeds and one baseline, 2 scenarios x 2 traces."""
    rows = []
    for pol, base in (("a", 1.0), ("b", 0.0)):
        for s in (0, 1):
            for sc in ("x", "y"):
                for k in (10, 11):
                    rows.append({"policy": pol, "agent": "q_learning", "preset": "balanced", "exclude": "",
                                 "train_seed": s, "scenario": sc, "workload_seed": k,
                                 "return_balanced": base + s + (k - 10) * 0.5, "sla_pct": 2.0 * s,
                                 "dropped_pct": 0.0, "mean_servers": 5.0 + s, "scaling_actions": 3.0,
                                 "reversal_pct": 10.0})
    agent = pd.DataFrame(rows)
    base = pd.DataFrame([{"policy": "thr", "scenario": sc, "workload_seed": k, "return_balanced": -1.0 + (k - 10),
                          "sla_pct": 1.0, "dropped_pct": 0.0, "mean_servers": 6.0, "scaling_actions": 2.0,
                          "reversal_pct": 0.0} for sc in ("x", "y") for k in (10, 11)])
    return agent, base


# --------------------------------------------------------------------------- tables
def test_summary_table_protocol():
    """Agents: mean/std over training seeds of per-seed means (R5); baselines: over traces (Module 5)."""
    agent, base = _episodes()
    S = R.summary_table(agent, base, metrics=["return_balanced", "sla_pct"]).set_index(["policy", "scenario"])
    assert S.loc[("a", "all"), "return_balanced_mean"] == pytest.approx(1.0 + 0.5 + 0.25)   # seeds 1.25, 2.25
    assert S.loc[("a", "all"), "return_balanced_std"] == pytest.approx(np.std([1.25, 2.25], ddof=1))
    assert S.loc[("a", "x"), "sla_pct_mean"] == pytest.approx(1.0)
    assert S.loc[("thr", "all"), "return_balanced_std"] == pytest.approx(np.std([-1, 0, -1, 0], ddof=1))
    ref = summarize_over_seeds(agent, ["return_balanced", "sla_pct"]).set_index(["policy", "scenario"])
    assert np.allclose(S.loc[ref.index, ref.columns.drop(["n_train_seeds", "episodes"])],
                       ref.drop(columns=["n_train_seeds", "episodes"]))
    b = summarize(base, metrics=["return_balanced", "sla_pct"]).set_index(["policy", "scenario"])
    assert np.allclose(S.loc[b.index, b.columns.drop("episodes")], b.drop(columns="episodes"))


def test_paired_rows_and_per_seed():
    agent, base = _episodes()
    ep = R.all_episodes(agent, base)
    d = R.paired_rows(ep, [("a", "b"), ("a", "thr")], "return_balanced", ["x", "y"]).set_index("b")
    assert d.loc["b", "mean"] == pytest.approx(1.0) and d.loc["b", "wins"] == 4 and d.loc["b", "n"] == 4
    assert d.loc["thr", "mean_x"] == pytest.approx(2.25)          # a: 1.5 / 2.0 per trace, thr: -1 / 0
    ps = R.per_seed_table(agent)
    assert len(ps) == 4 and set(ps.columns) >= {"experiment", "train_seed", "return_own", "sla_pct"}
    assert ps.set_index(["experiment", "train_seed"]).loc[("a", 1), "return_own"] == pytest.approx(2.25)


def test_compare_frames_skips_cells_the_old_table_never_computed():
    new = pd.DataFrame({"policy": ["a", "b"], "scenario": ["all", "all"], "m_mean": [1.0, 2.0], "n_mean": [3.0, 4.0]})
    old = new.copy()
    c = R.compare_frames(new, old, ["policy", "scenario"])
    assert c["max_abs_diff"] == 0 and c["cells"] == 4 and R.verdict(c["max_abs_diff"]) == "identical"
    old.loc[1, "n_mean"] = np.nan                                       # not computed by the earlier module
    c = R.compare_frames(new, old, ["policy", "scenario"])
    assert c["cells"] == 3 and R.verdict(c["max_abs_diff"]) == "identical"
    new2 = new.copy()
    new2.loc[0, "m_mean"] = np.nan                                      # missing in the regenerated table
    assert R.verdict(R.compare_frames(new2, new, ["policy", "scenario"])["max_abs_diff"]) == "DIFFERENT"
    new3 = new.copy()
    new3.loc[0, "m_mean"] += 1e-3
    assert R.verdict(R.compare_frames(new3, new, ["policy", "scenario"])["max_abs_diff"]) == "DIFFERENT"
    assert R.verdict(1e-12) == "identical" and R.verdict(1e-8) == "rounding only"
    assert R.compare_frames(new, old.assign(policy=["z", "w"]), ["policy", "scenario"])["missing_rows"] == 2


# --------------------------------------------------------------------------- quoted numbers
def test_check_claims_statuses(tmp_path):
    agent, base = _episodes()
    S = R.summary_table(agent, base, metrics=["return_balanced", "sla_pct"])
    ep = R.all_episodes(agent, base)
    ref = pd.DataFrame({"policy": ["o", "o"], "scenario": ["x", "y"], "return_balanced": [-1.0, -2.0]})
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump({"claims": [
        {"id": "ok1", "source": "s", "quoted": "1.75", "summary": {"policy": "a", "metric": "return_balanced"}},
        {"id": "ok2", "source": "s", "quoted": "+1.0", "paired": {"a": "a", "b": "b", "metric": "return_balanced"}},
        {"id": "ok3", "source": "s", "quoted": "4", "paired": {"a": "a", "b": "b", "metric": "return_balanced",
                                                             "stat": "wins"}},
        {"id": "ok4", "source": "s", "quoted": "−1.5", "reference": {"policy": "o", "metric": "return_balanced"}},
        {"id": "tie", "source": "s", "quoted": "1.7", "summary": {"policy": "a", "metric": "return_balanced"}},
        {"id": "bad", "source": "s", "quoted": "1.9", "summary": {"policy": "a", "metric": "return_balanced"}},
        {"id": "gone", "source": "s", "quoted": "1.0", "summary": {"policy": "nope", "metric": "sla_pct"}},
    ]}, allow_unicode=True))
    claims = R.load_claims(f)
    st = R.check_claims(claims, S, ep, ref).set_index("id")["status"]
    assert st.to_dict() == {"ok1": "ok", "ok2": "ok", "ok3": "ok", "ok4": "ok", "tie": "rounding tie",
                            "bad": "MISMATCH", "gone": "missing"}
    assert R.decimals("-257.15") == 2 and R.decimals("48") == 0


def test_load_claims_rejects_bad_entries(tmp_path):
    f = tmp_path / "c.yaml"
    for bad in ({"claims": [{"id": "x", "source": "s", "quoted": "1"}]},
                {"claims": [{"id": "x", "source": "s", "quoted": "1", "summary": {}, "paired": {}}]},
                {"claims": [{"id": "x", "source": "s", "quoted": "1", "summary": {}},
                            {"id": "x", "source": "s", "quoted": "2", "summary": {}}]},
                {"claims": [{"id": "x", "source": "s", "quoted": "abc", "summary": {}}]},
                {"other": []}):
        f.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError):
            R.load_claims(f)


def test_default_claims_refer_to_known_policies_and_metrics(cfg):
    """Every quoted number in configs/report_claims.yaml names a registry experiment or a baseline the runner
    writes, and a metric the evaluation harness produces."""
    reg = load_registry(DEFAULT_REGISTRY)
    known = set(reg) | set(baseline_policies(cfg, [s.exclude_scenarios for s in reg.values()]))
    metrics = set(R.REPORT_METRICS)
    claims = R.load_claims()
    assert len(claims) >= 150
    for c in claims:
        q = c.get("summary") or c.get("paired") or c.get("reference")
        if "reference" in c:
            assert q["policy"] in {"oracle", "lag1", "static_min"}
            continue
        for p in ([q["policy"]] if "summary" in c else [q["a"], q["b"]]):
            assert p in known, (c["id"], p)
        assert q["metric"] in metrics, (c["id"], q["metric"])
        assert q.get("scenario", "all") in list(cfg.evaluation.scenarios) + ["all"]
    assert {c["id"].split("-")[0] for c in claims} == {"m5", "m6", "m7", "m8", "m9"}


# --------------------------------------------------------------------------- Figure 9.1 label fix
def test_label_groups_merges_coincident_points_only():
    import report_reward_study as rr
    g = rr.label_groups([(8.06, 3.53, "balanced"), (8.10, 3.41, "sla_focused")])
    assert g == [(8.06, 3.53, ["balanced", "sla_focused"])]                       # DQN λ 1 / λ 4 (Module 9 Mac)
    g = rr.label_groups([(8.19, 6.19, "balanced"), (9.36, 1.87, "sla_focused")])  # Q-Learning: two labels
    assert [k for _, _, k in g] == [["balanced"], ["sla_focused"]]
    assert rr.label_groups([]) == []


def test_module_figures_keep_their_default_titles():
    import inspect

    import report_reward_study as rr
    import report_unseen as ru
    assert inspect.signature(rr.fig_frontier).parameters["fig_title"].default.startswith("Figure 9.1")
    assert inspect.signature(rr.fig_curves).parameters["fig_title"].default.startswith("Figure 9.3")
    assert inspect.signature(rr.fig_rollout).parameters["fig_title"].default == "default"
    assert inspect.signature(ru.fig_bars).parameters["fig_title"].default.startswith("Figure 8.1")


def test_import_is_light():
    code = ("import sys; import autoscale_rl.report as r; "
            "print('torch' in sys.modules, 'gymnasium' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


# --------------------------------------------------------------------------- end to end (tiny runs)
def test_make_report_figures_end_to_end(tmp_path, small_cfg):
    """Tiny registry shaped like the real one (both agents x 3 presets + spike held out), the Module 8/9 report
    scripts, then the Module 10 script: 9 figures, Tables 1-8 + A1-A3, module tables reproduced exactly, and a
    wrong quoted number fails the run."""
    lines = ["experiments:"]
    for agent, eps in (("q_learning", 6), ("dqn", 2)):
        for p in PRESETS:
            lines.append(f"  - {{id: {agent}_{p}, agent: {agent}, preset: {p}, seeds: [0, 1], episodes: {eps}, eval_every: 1}}")
        lines.append(f"  - {{id: {agent}_balanced_no_spike, agent: {agent}, preset: balanced, exclude_scenarios: [spike], "
                     f"seeds: [0, 1], episodes: {eps}, eval_every: 1}}")
    reg = tmp_path / "reg.yaml"
    reg.write_text("\n".join(lines) + "\n")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(small_cfg.to_dict(), sort_keys=False))
    root, out = tmp_path / "exp", tmp_path / "out"
    run_experiments(list(load_registry(reg).values()), small_cfg, root, log=lambda *_: None)
    common = ["--config", str(cfg_path), "--registry", str(reg), "--root", str(root)]
    for script in ("report_reward_study.py", "report_unseen.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *common, "--out", str(out / "mod"),
                            "--no-plots"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    base = pd.read_csv(root / "_baselines" / "episodes.csv")
    thr = f"{base[base.policy == 'threshold'].sla_pct.mean():.2f}"
    claims = tmp_path / "claims.yaml"
    claims.write_text(yaml.safe_dump({"claims": [
        {"id": "m5-thr", "source": "test", "quoted": thr, "summary": {"policy": "threshold", "metric": "sla_pct"}}]}))
    rep = out / "report"
    args = [sys.executable, str(ROOT / "scripts" / "make_report_figures.py"), *common, "--tables", str(out / "mod" / "tables"),
            "--claims", str(claims), "--out", str(rep)]
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr
    md = (rep / "report_tables.md").read_text()
    for t in [f"**Table {n} " for n in range(1, 9)] + ["**Table A1 ", "**Table A2 ", "**Table A3 "]:
        assert t in md, t
    figs = sorted(p.name for p in (rep / "figures").glob("*.png"))
    assert len(figs) == 9 and all((rep / "figures" / f).stat().st_size > 10_000 for f in figs)
    cap = (rep / "captions.md").read_text()
    assert all(f"`figures/{f}`" in cap for f in figs) and "not generated" not in cap
    con = pd.read_csv(rep / "tables" / "consistency.csv").set_index("file")["verdict"]
    for f in ("unseen_summary.csv", "reward_summary.csv", "reward_cross.csv", "reward_reference.csv"):
        assert con[f] == "identical", (f, con[f])
    assert con["q_learning_summary.csv"] == "not found"
    cons = pd.read_csv(rep / "tables" / "consolidated.csv")
    assert set(cons.policy) >= {f"{a}_{p}" for a in ("q_learning", "dqn") for p in PRESETS} | {"threshold", "static_p95_pooled"}
    assert (pd.read_csv(rep / "tables" / "claims_check.csv").status == "ok").all()
    # a quoted number that the results do not support fails the run
    claims.write_text(yaml.safe_dump({"claims": [
        {"id": "m5-thr", "source": "test", "quoted": f"{float(thr) + 1:.2f}",
         "summary": {"policy": "threshold", "metric": "sla_pct"}}]}))
    r = subprocess.run(args + ["--no-plots"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 1 and "CHECK FAILED" in r.stdout
