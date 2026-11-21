"""Experiment runner (Module 8 of autoscale_rl).

One experiment = one learning agent (``q_learning`` or ``dqn``) trained under one reward preset, with
an optional set of scenarios held out of training, for several training seeds. The runner

1. trains each (experiment, seed) with the Module 6 loop ``training.train`` (unchanged),
2. saves the agent, re-loads it and evaluates the greedy policy on the test traces
   (``evaluation.seeds`` = 2**30 + i, all ``evaluation.scenarios``) with the Module 5 harness,
3. writes everything under ``<root>/<experiment id>/`` (never shared between experiments).

Experiments are listed in a registry (``configs/experiments.yaml``) so later modules (the reward
study, Module 9) only add entries. ``scripts/run_experiments.py`` is the command-line front end.

Hold-out rules (unseen-workload test, proposal RQ5)
---------------------------------------------------
* training traces never come from a held-out scenario (``env.exclude_scenarios``, Module 4);
* greedy validation during training also skips held-out scenarios, so not even the learning curve
  sees them;
* the held-out scenario is evaluated on the same test traces as every other policy; episode rows
  carry ``held_out = True`` for it.

Output layout (``<root>`` defaults to ``results/experiments``)::

    <id>/spec.json                      resolved spec + the config sections that affect the run
    <id>/seed<s>/agent/...              saved agent (QLearningAgent / DQNAgent format)
    <id>/seed<s>/history.csv            one row per training episode
    <id>/seed<s>/validation.csv         validation summaries over training
    <id>/seed<s>/episodes.csv           test episodes of this seed
    <id>/seed<s>/traces/*.csv           per-step test traces (first test seed of each scenario)
    <id>/seed<s>/done.json              written last; a seed with this file is complete
    <id>/{history,validation,episodes,summary}.csv   all seeds combined (``collect``)
    _baselines/episodes.csv, summary.csv            non-learning baselines on the same test traces

Re-running an experiment with an identical spec and config resumes (complete seeds are skipped);
a different spec or config under an existing id raises ``ExperimentConflict`` unless ``force``.

Original implementation (no counterpart in the reference repository).
"""

from __future__ import annotations

import json
import multiprocessing
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .evaluation import evaluate, evaluate_many, summarize
from .policies.baselines import make_baselines, quantile_label
from .reward import REWARD_PRESETS
from .workloads import SCENARIOS

AGENTS = ("q_learning", "dqn")
DEFAULT_REGISTRY = Path(__file__).resolve().parent.parent / "configs" / "experiments.yaml"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "results" / "experiments"
BASELINE_DIR = "_baselines"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
# config sections that change what an experiment trains or how it is tested (fingerprint)
_COMMON_SECTIONS = ("cluster", "workload", "simulator", "reward", "env", "training", "evaluation")

# metrics carried into experiment summaries
SUMMARY_METRICS = ("return_env", "sla_pct", "dropped_pct", "mean_servers", "cost", "mean_cpu_util",
                   "scaling_actions", "reversals", "reversal_pct", "futile_requests", "over_pct", "under_pct",
                   "mean_excess_servers", "mean_shortfall_servers") + tuple(f"return_{p}" for p in REWARD_PRESETS)


class ExperimentConflict(RuntimeError):
    """An experiment directory exists with a different spec or config."""


# --------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class ExperimentSpec:
    """One registry entry. ``None`` fields take their value from the project config at run time.

    id: directory name and policy label (lower-case letters, digits, ``_``, ``-``).
    agent: ``q_learning`` or ``dqn``.
    preset: reward preset used for training (``None`` -> ``env.reward_preset``).
    exclude_scenarios: scenarios held out of training (and of validation).
    seeds: training seeds (``None`` -> ``training.seeds``).
    episodes: training episodes per seed (``None`` -> the agent section's ``n_episodes``).
    eval_every: validation period (``None`` -> ``training.eval_every``); does not change training.
    description: free text for tables.
    """

    id: str
    agent: str
    preset: str | None = None
    exclude_scenarios: tuple[str, ...] = ()
    seeds: tuple[int, ...] | None = None
    episodes: int | None = None
    eval_every: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID_RE.match(self.id) or self.id == BASELINE_DIR:
            raise ValueError(f"invalid experiment id {self.id!r} (lower-case letters, digits, '_', '-')")
        if self.agent not in AGENTS:
            raise ValueError(f"{self.id}: agent must be one of {AGENTS}, got {self.agent!r}")
        if self.preset is not None and not isinstance(self.preset, str):
            raise ValueError(f"{self.id}: preset must be a string")
        excl = tuple(self.exclude_scenarios or ())
        bad = [s for s in excl if s not in SCENARIOS]
        if bad:
            raise ValueError(f"{self.id}: unknown scenarios in exclude_scenarios: {bad}")
        if len(set(excl)) != len(excl):
            raise ValueError(f"{self.id}: exclude_scenarios repeats a scenario")
        if len(excl) >= len(SCENARIOS):
            raise ValueError(f"{self.id}: exclude_scenarios must leave at least one training scenario")
        object.__setattr__(self, "exclude_scenarios", tuple(sorted(excl, key=SCENARIOS.index)))
        if self.seeds is not None:
            seeds = tuple(self.seeds)
            if not seeds or len(set(seeds)) != len(seeds) or any(
                    isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in seeds):
                raise ValueError(f"{self.id}: seeds must be distinct non-negative ints")
            object.__setattr__(self, "seeds", tuple(int(s) for s in seeds))
        for name, minimum in (("episodes", 1), ("eval_every", 0)):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum):
                raise ValueError(f"{self.id}: {name} must be an int >= {minimum}, got {v!r}")
        if not isinstance(self.description, str):
            raise ValueError(f"{self.id}: description must be a string")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentSpec":
        if not isinstance(data, Mapping):
            raise ValueError(f"experiment entry must be a mapping, got {type(data).__name__}")
        data = dict(data)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"experiment {data.get('id')!r}: unknown keys {sorted(unknown)}")
        for k in ("exclude_scenarios", "seeds"):
            if k in data and data[k] is not None:
                if isinstance(data[k], (str, bytes)) or not isinstance(data[k], Iterable):
                    raise ValueError(f"experiment {data.get('id')!r}: {k} must be a list")
                data[k] = tuple(data[k])
        if data.get("exclude_scenarios") is None:
            data.pop("exclude_scenarios", None)
        return cls(**data)

    def to_dict(self) -> dict:
        return {"id": self.id, "agent": self.agent, "preset": self.preset,
                "exclude_scenarios": list(self.exclude_scenarios),
                "seeds": None if self.seeds is None else list(self.seeds),
                "episodes": self.episodes, "eval_every": self.eval_every, "description": self.description}

    def resolve(self, cfg) -> "ResolvedSpec":
        """Fill ``None`` fields from the project config and check the preset exists."""
        preset = self.preset or cfg.env.reward_preset
        if preset not in cfg.reward.presets:
            raise ValueError(f"{self.id}: reward preset {preset!r} not in reward.presets {sorted(cfg.reward.presets)}")
        agent_cfg = getattr(cfg, self.agent)
        return ResolvedSpec(
            id=self.id, agent=self.agent, preset=preset, exclude_scenarios=self.exclude_scenarios,
            seeds=tuple(self.seeds) if self.seeds is not None else tuple(cfg.training.seeds),
            episodes=self.episodes or int(agent_cfg.n_episodes),
            eval_every=cfg.training.eval_every if self.eval_every is None else int(self.eval_every),
            description=self.description,
        )


@dataclass(frozen=True)
class ResolvedSpec:
    """An ``ExperimentSpec`` with every value concrete (what is actually run)."""

    id: str
    agent: str
    preset: str
    exclude_scenarios: tuple[str, ...]
    seeds: tuple[int, ...]
    episodes: int
    eval_every: int
    description: str = ""

    @property
    def held_out(self) -> tuple[str, ...]:
        return self.exclude_scenarios

    def train_scenarios(self, scenarios: Sequence[str] = SCENARIOS) -> list[str]:
        return [s for s in scenarios if s not in self.exclude_scenarios]

    def to_dict(self) -> dict:
        return {"id": self.id, "agent": self.agent, "preset": self.preset,
                "exclude_scenarios": list(self.exclude_scenarios), "seeds": list(self.seeds),
                "episodes": self.episodes, "eval_every": self.eval_every, "description": self.description}


def load_registry(path: str | Path | None = None) -> dict[str, ExperimentSpec]:
    """Read ``experiments:`` (a list of entries) from a YAML registry; ids must be unique."""
    path = Path(path) if path is not None else DEFAULT_REGISTRY
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, Mapping) or set(raw) != {"experiments"}:
        raise ValueError(f"{path}: expected a single top-level key 'experiments'")
    entries = raw["experiments"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: 'experiments' must be a non-empty list")
    specs: dict[str, ExperimentSpec] = {}
    for e in entries:
        spec = ExperimentSpec.from_dict(e)
        if spec.id in specs:
            raise ValueError(f"{path}: duplicate experiment id {spec.id!r}")
        specs[spec.id] = spec
    return specs


def select(specs: Mapping[str, ExperimentSpec], ids: Sequence[str] | None) -> list[ExperimentSpec]:
    """Registry entries by id (all, in registry order, if ``ids`` is empty or None)."""
    if not ids:
        return list(specs.values())
    missing = [i for i in ids if i not in specs]
    if missing:
        raise KeyError(f"unknown experiment id(s): {missing}; known: {list(specs)}")
    return [specs[i] for i in ids]


# --------------------------------------------------------------------------- fingerprint / dirs
def fingerprint(spec: ResolvedSpec, cfg) -> dict:
    """What determines an experiment's results: the resolved spec and the relevant config sections.
    ``eval_every`` is recorded but excluded from the comparison (it never changes training)."""
    full = cfg.to_dict()
    sections = {k: full[k] for k in _COMMON_SECTIONS + (spec.agent,)}
    return {"spec": spec.to_dict(), "config": sections}


def _comparable(fp: dict) -> dict:
    out = json.loads(json.dumps(fp))
    out["spec"].pop("eval_every", None)
    out["spec"].pop("description", None)
    return out


def experiment_dir(root: str | Path, exp_id: str) -> Path:
    return Path(root) / exp_id


def seed_dir(root: str | Path, exp_id: str, seed: int) -> Path:
    return experiment_dir(root, exp_id) / f"seed{int(seed)}"


def prepare(spec: ResolvedSpec, cfg, root: str | Path, *, force: bool = False) -> Path:
    """Create ``<root>/<id>/`` with ``spec.json``. Same fingerprint -> keep (resume); different
    fingerprint -> ``ExperimentConflict`` unless ``force`` (then the directory is deleted)."""
    d = experiment_dir(root, spec.id)
    fp = fingerprint(spec, cfg)
    sj = d / "spec.json"
    if sj.exists():
        old = json.loads(sj.read_text())
        if _comparable(old) != _comparable(fp):
            if not force:
                raise ExperimentConflict(
                    f"{d} holds results for a different spec/config; use a new id or force=True (--force)")
            shutil.rmtree(d)
    elif d.exists() and any(d.iterdir()):
        if not force:
            raise ExperimentConflict(f"{d} exists without spec.json; remove it or use force=True (--force)")
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    sj.write_text(json.dumps(fp, indent=2))
    return d


def fingerprint_status(spec: ResolvedSpec, cfg, root: str | Path) -> str:
    """``new`` (no spec.json yet), ``same`` (stored fingerprint equals this spec + config: results are kept
    and nothing retrains) or ``CHANGED`` (a run would raise ExperimentConflict). Module 12, for --list."""
    sj = experiment_dir(root, spec.id) / "spec.json"
    if not sj.exists():
        return "new"
    return "same" if _comparable(json.loads(sj.read_text())) == _comparable(fingerprint(spec, cfg)) else "CHANGED"


def is_done(root: str | Path, exp_id: str, seed: int) -> bool:
    return (seed_dir(root, exp_id, seed) / "done.json").exists()


# --------------------------------------------------------------------------- agents / envs
def make_train_env(spec: ResolvedSpec, cfg):
    from .env import env_from_config
    return env_from_config(cfg, reward_preset_name=spec.preset, exclude_scenarios=spec.exclude_scenarios)


def make_test_env(spec: ResolvedSpec, cfg):
    """Test traces are chosen explicitly by the harness, so the hold-out setting is irrelevant here;
    the preset only sets ``return_env`` (every preset's return is computed anyway)."""
    from .env import env_from_config
    return env_from_config(cfg, reward_preset_name=spec.preset)


def build_agent(agent: str, env, cfg, seed: int, name: str | None = None):
    if agent == "q_learning":
        from .agents import QLearningAgent
        return QLearningAgent.for_env(env, cfg.q_learning, seed=seed, name=name or agent)
    if agent == "dqn":
        import torch
        torch.set_num_threads(1)          # as in Module 7: one thread per run, results per machine reproducible
        from .agents import DQNAgent
        return DQNAgent.for_env(env, cfg.dqn, seed=seed, name=name or agent)
    raise ValueError(f"unknown agent {agent!r}")


def load_agent(agent: str, directory: str | Path):
    if agent == "q_learning":
        from .agents import QLearningAgent
        return QLearningAgent.load(directory)
    if agent == "dqn":
        import torch
        torch.set_num_threads(1)
        from .agents import DQNAgent
        return DQNAgent.load(directory)
    raise ValueError(f"unknown agent {agent!r}")


# --------------------------------------------------------------------------- one (experiment, seed)
def run_seed(spec: ResolvedSpec, cfg, seed: int, root: str | Path, *, keep_traces: bool = True) -> dict:
    """Train one seed, save, re-load, evaluate on the test traces; write the seed directory.

    Returns a small dict (no agent) so it can cross process boundaries.
    """
    from .training import train

    sd = seed_dir(root, spec.id, seed)
    if sd.exists():
        shutil.rmtree(sd)                 # an incomplete seed (no done.json) is redone from scratch
    sd.mkdir(parents=True)
    env = make_train_env(spec, cfg)
    agent = build_agent(spec.agent, env, cfg, seed)
    val_scenarios = spec.train_scenarios(cfg.evaluation.scenarios)
    res = train(agent, env, spec.episodes, seed, eval_every=spec.eval_every,
                val_seeds=cfg.training.val_seeds, val_scenarios=val_scenarios)
    adir = sd / "agent"
    agent.save(adir)
    tag = {"experiment": spec.id, "agent": spec.agent, "preset": spec.preset, "train_seed": seed}
    for df in (res.history, res.validation):
        for i, (k, v) in enumerate(tag.items()):
            df.insert(i, k, v)
    res.history.to_csv(sd / "history.csv", index=False)
    res.validation.to_csv(sd / "validation.csv", index=False)

    test_env = make_test_env(spec, cfg)
    loaded = load_agent(spec.agent, adir)
    loaded.check_compatible(test_env)
    scen, test_seeds = cfg.evaluation.scenarios, cfg.evaluation.seeds
    keep = [(s, test_seeds[0]) for s in scen] if keep_traces else False
    t0 = time.perf_counter()
    ev = evaluate(loaded, test_env, scen, test_seeds, policy_name=spec.id, keep_traces=keep,
                  trace_dir=(sd / "traces") if keep_traces else None)
    episodes = tag_episodes(ev.episodes, spec, seed)
    episodes.to_csv(sd / "episodes.csv", index=False)
    info = {"experiment": spec.id, "seed": seed, "train_seconds": res.seconds,
            "eval_seconds": time.perf_counter() - t0, "episodes_trained": spec.episodes,
            "ms_per_episode": 1000.0 * res.seconds / spec.episodes,
            "train_scenarios": spec.train_scenarios(), "val_scenarios": list(val_scenarios)}
    for k in ("grad_steps", "env_steps", "n_parameters"):
        if hasattr(agent, k):
            info[k] = int(getattr(agent, k))
    if hasattr(agent, "coverage"):
        info.update({k: (int(v) if float(v).is_integer() else float(v)) for k, v in agent.coverage().items()})
    (sd / "done.json").write_text(json.dumps(info, indent=2))
    return info


def tag_episodes(episodes: pd.DataFrame, spec: ResolvedSpec, seed: int | float) -> pd.DataFrame:
    ep = episodes.copy()
    ep.insert(1, "experiment", spec.id)
    ep.insert(2, "agent", spec.agent)
    ep.insert(3, "preset", spec.preset)
    ep.insert(4, "exclude", ",".join(spec.exclude_scenarios))
    ep.insert(5, "train_seed", seed)
    ep["held_out"] = ep["scenario"].isin(spec.exclude_scenarios)
    return ep


def _run_seed_job(args) -> dict:
    spec, cfg, seed, root, keep = args
    return run_seed(spec, cfg, seed, root, keep_traces=keep)


# --------------------------------------------------------------------------- aggregation
def summarize_over_seeds(episodes: pd.DataFrame, metrics: Sequence[str] = SUMMARY_METRICS,
                         by: str = "policy") -> pd.DataFrame:
    """Per (policy, scenario): mean over test traces for each training seed, then mean and sample std
    over training seeds (R5) — the Module 6/7 protocol. Adds ``scenario == "all"`` (pooled)."""
    metrics = [m for m in metrics if m in episodes]
    ep = pd.concat([episodes, episodes.assign(scenario="all")], ignore_index=True)
    per_seed = ep.groupby([by, "scenario", "train_seed"], sort=False)[metrics].mean()
    g = per_seed.groupby(level=[by, "scenario"], sort=False)
    out = pd.concat({"mean": g.mean(), "std": g.std(ddof=1)}, axis=1)
    out.columns = [f"{m}_{s}" for s, m in out.columns]
    out.insert(0, "episodes", ep.groupby([by, "scenario"], sort=False).size())
    out.insert(0, "n_train_seeds", g.size())
    return out.reset_index()


def collect(spec: ResolvedSpec, root: str | Path) -> dict[str, pd.DataFrame]:
    """Combine the seed directories of a finished experiment; write the experiment-level CSVs."""
    d = experiment_dir(root, spec.id)
    missing = [s for s in spec.seeds if not is_done(root, spec.id, s)]
    if missing:
        raise RuntimeError(f"{spec.id}: seeds {missing} not finished")
    out = {}
    for name in ("history", "validation", "episodes"):
        out[name] = pd.concat([pd.read_csv(seed_dir(root, spec.id, s) / f"{name}.csv", keep_default_na=False,
                                           na_values=[""]) for s in spec.seeds], ignore_index=True)
        out[name].to_csv(d / f"{name}.csv", index=False)
    out["episodes"]["exclude"] = out["episodes"]["exclude"].fillna("").astype(str)
    out["summary"] = summarize_over_seeds(out["episodes"])
    out["summary"].to_csv(d / "summary.csv", index=False)
    out["runs"] = pd.DataFrame([json.loads((seed_dir(root, spec.id, s) / "done.json").read_text())
                                for s in spec.seeds])
    return out


def load_results(root: str | Path, exp_id: str) -> dict[str, pd.DataFrame]:
    """Experiment-level CSVs written by ``collect`` (plus ``spec``)."""
    d = experiment_dir(root, exp_id)
    out = {n: pd.read_csv(d / f"{n}.csv", keep_default_na=False, na_values=[""])
           for n in ("history", "validation", "episodes", "summary")}
    out["episodes"]["exclude"] = out["episodes"]["exclude"].fillna("").astype(str)
    out["spec"] = json.loads((d / "spec.json").read_text())["spec"]
    return out


# --------------------------------------------------------------------------- baselines
def baseline_policies(cfg, holdouts: Iterable[Sequence[str]] = ()) -> dict:
    """The Module 5 baselines (per-scenario static) plus pooled static baselines:
    ``static_<q>_pooled`` (fitted on all scenarios) and ``static_<q>_no_<x>`` for every hold-out set
    (fitted without the held-out scenarios, so they never see them, like the agents)."""
    pols = dict(make_baselines(cfg))
    label = f"static_{quantile_label(cfg.baselines.static_quantile)}"
    pooled = make_baselines(cfg, per_scenario_static=False, fit_scenarios=SCENARIOS)[label]
    pooled.name = f"{label}_pooled"
    pols[pooled.name] = pooled
    for excl in sorted({tuple(h) for h in holdouts if h}):
        p = make_baselines(cfg, per_scenario_static=False,
                           fit_scenarios=[s for s in SCENARIOS if s not in excl])[label]
        p.name = f"{label}_no_" + "_".join(excl)
        pols[p.name] = p
    return pols


def run_baselines(cfg, root: str | Path, holdouts: Iterable[Sequence[str]] = (), *,
                  keep_traces: bool = True) -> pd.DataFrame:
    """Evaluate the baselines once on the test traces (deterministic; cheap; always recomputed)."""
    from .env import env_from_config
    d = Path(root) / BASELINE_DIR
    d.mkdir(parents=True, exist_ok=True)
    pols = baseline_policies(cfg, holdouts)
    env = env_from_config(cfg)
    scen, test_seeds = cfg.evaluation.scenarios, cfg.evaluation.seeds
    keep = [(s, test_seeds[0]) for s in scen] if keep_traces else False
    ev = evaluate_many(pols, env, scen, test_seeds, keep_traces=keep, trace_dir=(d / "traces") if keep_traces else None)
    ep = ev.episodes
    sizes = {n: (p.sizes if hasattr(p, "sizes") else None) for n, p in pols.items()}
    ep.to_csv(d / "episodes.csv", index=False)
    summarize(ep, metrics=[m for m in SUMMARY_METRICS if m in ep]).to_csv(d / "summary.csv", index=False)
    (d / "spec.json").write_text(json.dumps({"policies": list(pols), "static_sizes": sizes,
                                             "config": cfg.to_dict()}, indent=2, default=str))
    return ep


# --------------------------------------------------------------------------- orchestration
@dataclass
class RunReport:
    trained: list[tuple[str, int]] = field(default_factory=list)
    skipped: list[tuple[str, int]] = field(default_factory=list)
    seconds: float = 0.0
    results: dict[str, dict] = field(default_factory=dict)


def run_experiments(specs: Sequence[ExperimentSpec], cfg, root: str | Path = DEFAULT_ROOT, *, jobs: int = 1,
                    force: bool = False, keep_traces: bool = True, baselines: bool = True,
                    baseline_holdouts: Iterable[Sequence[str]] | None = None, log=print) -> RunReport:
    """Train and evaluate every (experiment, seed) not finished yet; then collect each experiment
    and (by default) evaluate the baselines on the same test traces.

    ``baseline_holdouts``: hold-out sets for the pooled static baselines (``static_<q>_no_<x>``). Default:
    those of ``specs``. Pass the hold-outs of the whole registry when running a subset, otherwise the
    rewritten ``_baselines/`` would lose plans other experiments' reports need (Module 9 fix)."""
    root = Path(root)
    resolved = [s.resolve(cfg) for s in specs]
    if len({r.id for r in resolved}) != len(resolved):
        raise ValueError("duplicate experiment ids")
    for r in resolved:
        prepare(r, cfg, root, force=force)
    rep = RunReport()
    todo = []
    for r in resolved:
        for s in r.seeds:
            (rep.skipped if is_done(root, r.id, s) else rep.trained).append((r.id, s))
            if not is_done(root, r.id, s):
                todo.append((r, cfg, s, root, keep_traces))
    if rep.skipped:
        log(f"resuming: {len(rep.skipped)} finished (experiment, seed) runs kept")
    t0 = time.perf_counter()
    if jobs > 1 and len(todo) > 1:
        # "spawn" (the macOS default) everywhere: fork() after torch has started threads can deadlock
        with ProcessPoolExecutor(min(jobs, len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            for info in ex.map(_run_seed_job, todo):
                log(f"  done {info['experiment']} seed {info['seed']}: {info['train_seconds']:.0f} s training")
    else:
        for job in todo:
            info = _run_seed_job(job)
            log(f"  done {info['experiment']} seed {info['seed']}: {info['train_seconds']:.0f} s training")
    rep.seconds = time.perf_counter() - t0
    for r in resolved:
        rep.results[r.id] = collect(r, root)
    if baselines:
        holdouts = [r.exclude_scenarios for r in resolved] if baseline_holdouts is None else \
            [tuple(h) for h in baseline_holdouts] + [r.exclude_scenarios for r in resolved]
        run_baselines(cfg, root, holdouts, keep_traces=keep_traces)
    return rep


# --------------------------------------------------------------------------- comparisons
T_CRIT_95 = {4: 2.776, 9: 2.262, 19: 2.093, 29: 2.045, 49: 2.010}


def paired_difference(a: pd.Series, b: pd.Series) -> dict:
    """a - b on identical traces (aligned by index): mean, 95 % t-interval, counts a > b (wins) and
    a < b (losses); ties count as neither.
    The trace is the sampling unit; each side should already be averaged over its training seeds."""
    a, b = a.align(b, join="inner")
    d = (a - b).to_numpy(dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least two paired traces")
    half = T_CRIT_95.get(n - 1, 1.96) * d.std(ddof=1) / np.sqrt(n)
    return {"mean": float(d.mean()), "median": float(np.median(d)), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "n": n}


def per_trace(episodes: pd.DataFrame, metric: str, by: str = "policy") -> pd.DataFrame:
    """Rows (scenario, workload_seed), one column per policy: the metric averaged over training seeds."""
    return episodes.groupby([by, "scenario", "workload_seed"])[metric].mean().unstack(by)
