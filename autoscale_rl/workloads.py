"""Synthetic workload (demand) traces for the five proposal scenarios.

A trace is a 1-D NumPy array of request rates (requests/s), one value per
simulation step (default: 5 minutes). Every trace starts at 00:00 of a
simulated day, so step ``t`` corresponds to hour ``t * step_minutes / 60``.

Design
------
* Each scenario first builds a *load fraction* profile in [0, 1], where 1.0
  means "the most demand the cluster can serve at max_servers without an SLA
  violation" (``ClusterConfig.max_feasible_demand``). The profile is then
  clipped to ``[0, headroom]`` and scaled to requests/s. This guarantees that
  an SLA violation is always avoidable by a good policy.
* Randomness comes only from ``np.random.default_rng(seed)``: same seed gives
  the identical trace, different seeds give different traces. Nothing touches
  NumPy's global random state.
* Scenario parameters not supplied by the caller are drawn per seed from
  modest ranges, so seeds differ in shape and level, not just noise.
* Training seeds are drawn from ``[0, EVAL_SEED_BASE)`` and evaluation seeds
  start at ``EVAL_SEED_BASE``, so the two sets can never overlap.

Attribution
-----------
Original code. The ``spike`` scenario is *conceptually* inspired by
``make_bursty_workload`` in rah-ds/Cloud-Autoscaling-using-RL
(src/env_configs.py @ 7b2eed4, MIT License). No code was copied; this
version injects additive bursts and keeps them within the feasible range
instead of multiplying the signal by 3-7x and clipping it.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from autoscale_rl.config import ClusterConfig, WorkloadConfig

SCENARIOS: tuple[str, ...] = ("steady", "gradual", "spike", "peak", "low")
EVAL_SEED_BASE: int = 2**30  # seeds >= this are reserved for evaluation


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _check_fraction(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


def _check_nonneg(name: str, value: float) -> float:
    value = float(value)
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _ar1_noise(rng: np.random.Generator, n: int, sigma: float, phi: float = 0.7) -> np.ndarray:
    """Zero-mean AR(1) noise with stationary std ``sigma``.

    Real request rates are autocorrelated (a busy minute is usually followed by
    another busy minute); white noise would make every step independent.
    """
    if sigma == 0.0:
        return np.zeros(n)
    innovations = rng.normal(0.0, sigma * np.sqrt(1.0 - phi**2), size=n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sigma)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + innovations[t]
    return out


# --------------------------------------------------------------------------
# scenario profiles (load fractions, before clipping and scaling)
# --------------------------------------------------------------------------
def _steady(rng, n, steps_per_day, *, level=None, noise=0.03):
    level = rng.uniform(0.35, 0.55) if level is None else _check_fraction("level", level)
    noise = _check_nonneg("noise", noise)
    return level + _ar1_noise(rng, n, noise)


def _gradual(rng, n, steps_per_day, *, start=None, end=None, direction=None, noise=0.03):
    """Slow linear shift between a low and a high level (up or down)."""
    lo = rng.uniform(0.15, 0.25)
    hi = rng.uniform(0.60, 0.75)
    if direction is None:
        direction = "up" if rng.random() < 0.5 else "down"
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")
    default_start, default_end = (lo, hi) if direction == "up" else (hi, lo)
    start = default_start if start is None else _check_fraction("start", start)
    end = default_end if end is None else _check_fraction("end", end)
    noise = _check_nonneg("noise", noise)
    return np.linspace(start, end, n) + _ar1_noise(rng, n, noise)


def _spike(
    rng,
    n,
    steps_per_day,
    *,
    base=None,
    spike_prob=0.02,
    min_len=3,
    max_len=12,
    min_height=0.40,
    max_height=0.60,
    noise=0.03,
):
    """Low baseline with sudden, short, additive bursts (flash crowds)."""
    base = rng.uniform(0.20, 0.30) if base is None else _check_fraction("base", base)
    spike_prob = _check_fraction("spike_prob", spike_prob)
    min_height = _check_fraction("min_height", min_height)
    max_height = _check_fraction("max_height", max_height)
    if not 1 <= int(min_len) <= int(max_len):
        raise ValueError("need 1 <= min_len <= max_len")
    if min_height > max_height:
        raise ValueError("need min_height <= max_height")
    noise = _check_nonneg("noise", noise)

    profile = base + _ar1_noise(rng, n, noise)
    starts = []
    t = 0
    while t < n:
        if rng.random() < spike_prob:
            starts.append(t)
            t += int(max_len) + 1  # no overlapping bursts
        else:
            t += 1
    if not starts:  # guarantee at least one burst so the scenario is never "steady"
        starts.append(int(rng.integers(0, n)))
    for s in starts:
        length = int(rng.integers(int(min_len), int(max_len) + 1))
        profile[s : s + length] += rng.uniform(min_height, max_height)
    return profile


def _peak(
    rng,
    n,
    steps_per_day,
    *,
    low=None,
    amplitude=None,
    peak_hour=20.0,
    sale_event=True,
    sale_height=None,
    sale_center_hour=None,
    sale_width_hours=None,
    noise=0.03,
):
    """Daily traffic cycle (quiet night, evening peak) plus an optional sale surge."""
    low = rng.uniform(0.15, 0.25) if low is None else _check_fraction("low", low)
    amplitude = rng.uniform(0.25, 0.35) if amplitude is None else _check_fraction("amplitude", amplitude)
    if not 0.0 <= float(peak_hour) < 24.0:
        raise ValueError("peak_hour must be in [0, 24)")
    noise = _check_nonneg("noise", noise)

    t = np.arange(n)
    day_frac = t / steps_per_day
    # raised cosine: 0 at (peak_hour - 12h), 1 at peak_hour
    cycle = 0.5 - 0.5 * np.cos(2 * np.pi * (day_frac - peak_hour / 24.0 + 0.5))
    profile = low + amplitude * cycle + _ar1_noise(rng, n, noise)

    if sale_event:
        height = rng.uniform(0.20, 0.30) if sale_height is None else _check_fraction("sale_height", sale_height)
        hours_total = n * 24.0 / steps_per_day
        if sale_center_hour is None:
            # place the sale inside the trace, away from the edges when possible
            lo_h, hi_h = (0.25 * hours_total, 0.75 * hours_total)
            sale_center_hour = rng.uniform(lo_h, hi_h)
        width = rng.uniform(1.0, 2.0) if sale_width_hours is None else _check_nonneg("sale_width_hours", sale_width_hours)
        center_step = sale_center_hour * steps_per_day / 24.0
        sigma_steps = max(width * steps_per_day / 24.0, 1e-9)
        profile = profile + height * np.exp(-0.5 * ((t - center_step) / sigma_steps) ** 2)
    return profile


def _low(rng, n, steps_per_day, *, level=None, noise=0.015):
    level = rng.uniform(0.06, 0.12) if level is None else _check_fraction("level", level)
    noise = _check_nonneg("noise", noise)
    return level + _ar1_noise(rng, n, noise)


_GENERATORS: dict[str, Callable[..., np.ndarray]] = {
    "steady": _steady,
    "gradual": _gradual,
    "spike": _spike,
    "peak": _peak,
    "low": _low,
}


def scenario_params(scenario: str) -> tuple[str, ...]:
    """Names of the optional parameters a scenario accepts (for docs and validation)."""
    _check_scenario(scenario)
    sig = inspect.signature(_GENERATORS[scenario])
    return tuple(p.name for p in sig.parameters.values() if p.kind is p.KEYWORD_ONLY)


def _check_scenario(scenario: str) -> None:
    if scenario not in _GENERATORS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def generate_workload(
    scenario: str,
    length: int | None = None,
    seed: int = 0,
    *,
    cluster: ClusterConfig | None = None,
    workload: WorkloadConfig | None = None,
    **params,
) -> np.ndarray:
    """Return a demand trace in requests/s, shape ``(length,)``, dtype float64.

    Args:
        scenario: one of ``SCENARIOS``.
        length: number of steps; defaults to ``workload.episode_length``.
        seed: non-negative int; fully determines the trace.
        cluster: used to compute the feasible demand ceiling.
        workload: step size, default length, and headroom.
        **params: optional scenario-specific overrides (see ``scenario_params``),
            expressed as load fractions of ``cluster.max_feasible_demand``.
    """
    _check_scenario(scenario)
    cluster = cluster or ClusterConfig()
    workload = workload or WorkloadConfig()
    n = workload.episode_length if length is None else int(length)
    if n < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    allowed = scenario_params(scenario)
    unknown = set(params) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {scenario!r}: {sorted(unknown)}; allowed: {allowed}")

    rng = np.random.default_rng(int(seed))
    profile = _GENERATORS[scenario](rng, n, workload.steps_per_day, **params)
    profile = np.clip(profile, 0.0, workload.headroom)
    return (profile * cluster.max_feasible_demand).astype(np.float64)


@dataclass(frozen=True)
class WorkloadSample:
    """A trace plus the information needed to reproduce and label it."""

    scenario: str
    seed: int
    demand: np.ndarray


def sample_training_workload(
    rng: np.random.Generator,
    *,
    length: int | None = None,
    cluster: ClusterConfig | None = None,
    workload: WorkloadConfig | None = None,
    scenarios: Iterable[str] = SCENARIOS,
    exclude: Iterable[str] = (),
) -> WorkloadSample:
    """Draw a random scenario and a training seed, then generate its trace.

    Use one ``rng`` per training run so the episode sequence is reproducible.
    ``exclude`` removes scenarios (e.g. hold out ``"spike"`` to test
    generalization to an unseen workload pattern).
    """
    scenarios = tuple(scenarios)
    exclude = tuple(exclude)
    for name in scenarios + exclude:
        _check_scenario(name)
    pool = [s for s in scenarios if s not in exclude]
    if not pool:
        raise ValueError("No scenarios left to sample after applying 'exclude'")
    scenario = pool[int(rng.integers(len(pool)))]
    seed = int(rng.integers(0, EVAL_SEED_BASE))
    demand = generate_workload(scenario, length, seed, cluster=cluster, workload=workload)
    return WorkloadSample(scenario=scenario, seed=seed, demand=demand)


def eval_seeds(n: int) -> list[int]:
    """``n`` evaluation seeds, guaranteed disjoint from training seeds."""
    if n < 0:
        raise ValueError("n must be >= 0")
    return [EVAL_SEED_BASE + i for i in range(n)]


def describe_workload(demand: np.ndarray, cluster: ClusterConfig | None = None) -> dict[str, float]:
    """Summary statistics used by tests, plots and the report."""
    cluster = cluster or ClusterConfig()
    demand = np.asarray(demand, dtype=float)
    median = float(np.median(demand))
    jumps = np.abs(np.diff(demand)) if demand.size > 1 else np.zeros(1)
    return {
        "mean": float(demand.mean()),
        "std": float(demand.std()),
        "min": float(demand.min()),
        "max": float(demand.max()),
        "peak_to_median": float(demand.max() / median) if median > 0 else float("inf"),
        "max_step_change": float(jumps.max()),
        "servers_needed_at_peak": float(np.ceil(demand.max() / (cluster.sla_util * cluster.server_capacity))),
        "feasible": bool(demand.max() <= cluster.max_feasible_demand + 1e-9),
    }
