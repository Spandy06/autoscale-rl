import numpy as np
import pytest

from autoscale_rl.config import ClusterConfig, WorkloadConfig
from autoscale_rl.workloads import (
    EVAL_SEED_BASE,
    SCENARIOS,
    describe_workload,
    eval_seeds,
    generate_workload,
    sample_training_workload,
    scenario_params,
)

CLUSTER = ClusterConfig()
WL = WorkloadConfig()
D_MAX = CLUSTER.max_feasible_demand
SEEDS = range(20)


# ---------------------------------------------------------------- basic contract
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("length", [1, 2, 288, 2000])
def test_shape_dtype_nonnegative_finite(scenario, length):
    d = generate_workload(scenario, length, seed=0)
    assert d.shape == (length,)
    assert d.dtype == np.float64
    assert np.all(np.isfinite(d))
    assert np.all(d >= 0.0)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_default_length_comes_from_config(scenario):
    assert generate_workload(scenario, seed=1).shape == (WL.episode_length,)
    short = WorkloadConfig(episode_length=50)
    assert generate_workload(scenario, seed=1, workload=short).shape == (50,)


# ---------------------------------------------------------------- reproducibility
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_identical_different_seed_differs(scenario):
    a = generate_workload(scenario, seed=7)
    b = generate_workload(scenario, seed=7)
    c = generate_workload(scenario, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_does_not_touch_global_numpy_rng():
    np.random.seed(123)
    expected = np.random.rand(3)
    np.random.seed(123)
    for s in SCENARIOS:
        generate_workload(s, seed=5)
    np.testing.assert_array_equal(np.random.rand(3), expected)


# ---------------------------------------------------------------- feasibility
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize(
    "cluster",
    [ClusterConfig(), ClusterConfig(max_servers=5, server_capacity=50.0, sla_util=0.7)],
)
def test_peak_demand_is_always_servable(scenario, cluster):
    for seed in range(50):
        d = generate_workload(scenario, 576, seed, cluster=cluster)
        assert d.max() <= WL.headroom * cluster.max_feasible_demand + 1e-9
        assert describe_workload(d, cluster)["feasible"]


def test_extreme_overrides_are_still_clipped_to_feasible():
    d = generate_workload("spike", 500, 0, base=1.0, min_height=1.0, max_height=1.0, spike_prob=1.0)
    assert d.max() <= WL.headroom * D_MAX + 1e-9


# ---------------------------------------------------------------- scenarios are distinct
def test_low_has_lowest_mean_for_every_seed():
    for seed in SEEDS:
        means = {s: generate_workload(s, seed=seed).mean() for s in SCENARIOS}
        assert min(means, key=means.get) == "low", means


def test_spike_has_the_most_abrupt_changes_for_every_seed():
    for seed in SEEDS:
        jumps = {s: describe_workload(generate_workload(s, seed=seed))["max_step_change"] for s in SCENARIOS}
        assert max(jumps, key=jumps.get) == "spike", jumps


def test_spike_has_highest_average_peak_to_median_ratio():
    avg = {
        s: np.mean([describe_workload(generate_workload(s, seed=k))["peak_to_median"] for k in SEEDS])
        for s in SCENARIOS
    }
    assert max(avg, key=avg.get) == "spike", avg


def test_spike_always_has_at_least_one_burst():
    for seed in range(30):
        d = generate_workload("spike", 288, seed, spike_prob=0.0, noise=0.0, base=0.2)
        assert d.max() >= (0.2 + 0.4) * D_MAX - 1e-6  # base + min_height


@pytest.mark.parametrize("direction,sign", [("up", 1), ("down", -1)])
def test_gradual_has_clear_trend(direction, sign):
    for seed in SEEDS:
        d = generate_workload("gradual", seed=seed, direction=direction)
        q = len(d) // 4
        change = d[-q:].mean() - d[:q].mean()
        # smallest drawn start->end gap is 0.35; quarter means of a ramp differ by 75% of it
        assert sign * change > 0.2 * D_MAX
        slope = np.polyfit(np.arange(len(d)), d, 1)[0]
        assert np.sign(slope) == sign


def test_gradual_random_direction_produces_both():
    directions = set()
    for seed in range(40):
        d = generate_workload("gradual", seed=seed)
        directions.add(d[-20:].mean() > d[:20].mean())
    assert directions == {True, False}


def test_peak_is_periodic_with_daily_cycle():
    spd = WL.steps_per_day
    for seed in SEEDS:
        d = generate_workload("peak", 2 * spd, seed, sale_event=False)
        x = d - d.mean()
        lag_corr = np.corrcoef(x[:-spd], x[spd:])[0, 1]
        half_corr = np.corrcoef(x[: -spd // 2], x[spd // 2 :])[0, 1]
        assert lag_corr > 0.8 and half_corr < 0, (lag_corr, half_corr)


def test_peak_evening_peak_and_sale_surge_location():
    spd = WL.steps_per_day
    d = generate_workload("peak", spd, 0, sale_event=False, noise=0.0, peak_hour=20.0)
    assert abs(np.argmax(d) - 20 * spd / 24) <= 1
    d = generate_workload("peak", spd, 0, noise=0.0, sale_center_hour=13.0, sale_height=0.3, peak_hour=20.0)
    surge = d - generate_workload("peak", spd, 0, noise=0.0, sale_event=False, peak_hour=20.0)
    assert abs(np.argmax(surge) - 13 * spd / 24) <= 1


# ---------------------------------------------------------------- parameters & errors
def test_override_sets_level():
    d = generate_workload("steady", 2000, 0, level=0.5, noise=0.0)
    np.testing.assert_allclose(d, 0.5 * D_MAX)


def test_scenario_params_lists_overrides():
    assert "spike_prob" in scenario_params("spike")
    assert "sale_event" in scenario_params("peak")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(scenario="nope"),
        dict(scenario="steady", length=0),
        dict(scenario="steady", seed=-1),
        dict(scenario="steady", seed=1.5),
        dict(scenario="steady", seed=None),
        dict(scenario="steady", seed=True),
        dict(scenario="steady", typo_param=1),
        dict(scenario="steady", level=1.5),
        dict(scenario="steady", noise=-0.1),
        dict(scenario="gradual", direction="sideways"),
        dict(scenario="spike", min_len=5, max_len=2),
        dict(scenario="spike", min_height=0.8, max_height=0.2),
        dict(scenario="peak", peak_hour=25),
    ],
)
def test_invalid_inputs_raise(kwargs):
    kwargs = {"seed": 0, **kwargs}
    with pytest.raises(ValueError):
        generate_workload(**kwargs)


# ---------------------------------------------------------------- training / evaluation sampling
def test_training_sampler_is_reproducible():
    a = [sample_training_workload(np.random.default_rng(42)) for _ in range(1)][0]
    b = sample_training_workload(np.random.default_rng(42))
    assert (a.scenario, a.seed) == (b.scenario, b.seed)
    np.testing.assert_array_equal(a.demand, b.demand)
    np.testing.assert_array_equal(a.demand, generate_workload(a.scenario, seed=a.seed))


def test_training_sampler_respects_exclude_and_covers_rest():
    rng = np.random.default_rng(0)
    seen = {sample_training_workload(rng, length=10, exclude=["spike"]).scenario for _ in range(200)}
    assert seen == set(SCENARIOS) - {"spike"}


def test_training_sampler_errors():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_training_workload(rng, exclude=SCENARIOS)
    with pytest.raises(ValueError):
        sample_training_workload(rng, exclude=["typo"])


def test_training_and_eval_seeds_are_disjoint():
    rng = np.random.default_rng(1)
    train = {sample_training_workload(rng, length=5).seed for _ in range(500)}
    evals = set(eval_seeds(100))
    assert max(train) < EVAL_SEED_BASE <= min(evals)
    assert train.isdisjoint(evals)
    assert eval_seeds(0) == []
