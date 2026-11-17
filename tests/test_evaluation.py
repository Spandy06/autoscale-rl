"""Tests for autoscale_rl.evaluation (Module 5): rollout, E9 metrics, evaluate, summarize."""

import numpy as np
import pandas as pd
import pytest

from autoscale_rl.config import ClusterConfig, ProjectConfig, WorkloadConfig
from autoscale_rl.env import CloudAutoscalingEnv, EnvConfig, env_from_config
from autoscale_rl.evaluation import (
    METRICS,
    EvaluationConfig,
    episode_metrics,
    evaluate,
    evaluate_many,
    rollout,
    summarize,
)
from autoscale_rl.policies import BasePolicy, CPUThresholdPolicy, RandomPolicy, StaticPolicy, make_baselines
from autoscale_rl.reward import REWARD_PRESETS
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP
from autoscale_rl.workloads import EVAL_SEED_BASE, SCENARIOS, eval_seeds, generate_workload

CL = ClusterConfig()
T = WorkloadConfig().episode_length
SEED = eval_seeds(1)[0]


class Scripted(BasePolicy):
    """Plays a fixed action sequence (for hand-checked metrics)."""

    name = "scripted"

    def __init__(self, actions):
        self.actions = list(actions)

    def reset(self, info=None):
        self.i = 0

    def act(self, obs, info=None):
        a = self.actions[self.i]
        self.i += 1
        return a


# ----------------------------------------------------------------- hand-computed episode
DEMAND = [850.0, 900.0, 300.0, 50.0, 1000.0]
ACTIONS = [ACTION_HOLD, ACTION_DOWN, ACTION_DOWN, ACTION_DOWN]   # n: 10 -> 10, 9, 8, 7


def hand_trace():
    return rollout(Scripted(ACTIONS), CloudAutoscalingEnv(), "custom", demand=DEMAND, initial_servers=10)


def test_hand_computed_metrics():
    #   step  n   d     util     flags            req  excess shortfall  balanced reward
    #   1     10  900   0.900    SLA               11   0      1         -0.50 - 1                   = -1.50
    #   2      9  300   0.333    -                  4   5      0         -0.45 - 0.05                = -0.50
    #   3      8   50   0.0625   over               1   7      0         -0.40 - 0.1 - 0.05          = -0.55
    #   4      7  1000  1.429    SLA, drop 300     12   0      5         -0.35 - 1 - 0.05 - 300/1700 = -1.57647
    m = episode_metrics(hand_trace())
    assert m["n_steps"] == 4
    assert m["mean_servers"] == pytest.approx(8.5) and m["server_steps"] == 34 and m["cost"] == 34
    assert m["mean_cpu_util"] == pytest.approx((0.9 + 300 / 900 + 50 / 800 + 1.0) / 4)
    assert m["sla_steps"] == 2 and m["sla_pct"] == pytest.approx(50.0)
    assert (m["scale_ups"], m["scale_downs"], m["scaling_actions"], m["futile_requests"]) == (0, 3, 3, 0)
    assert (m["over_steps"], m["under_steps"]) == (1, 1)
    assert m["over_pct"] == pytest.approx(25.0) and m["under_pct"] == pytest.approx(25.0)
    assert m["dropped_pct"] == pytest.approx(100 * 300 / 2250)
    assert m["mean_excess_servers"] == pytest.approx(3.0) and m["mean_shortfall_servers"] == pytest.approx(1.5)
    expected = -1.5 - 0.5 - 0.55 - (1.4 + 300 / 1700)
    assert m["return_env"] == pytest.approx(expected) and m["return_balanced"] == pytest.approx(expected)
    # cost_focused: SLA and drop weights x 0.25
    assert m["return_cost_focused"] == pytest.approx(-0.5 - 0.25 - 0.5 - 0.55 - 0.35 - 0.25 - 0.05 - 0.25 * 300 / 1700)


def test_trace_columns_and_time_index():
    tr = hand_trace()
    assert tr["t"].tolist() == [1, 2, 3, 4]
    assert tr["hour"].tolist() == pytest.approx([5 / 60, 10 / 60, 15 / 60, 20 / 60])
    assert tr["servers"].tolist() == [10, 9, 8, 7] and tr["prev_servers"].tolist() == [10, 10, 9, 8]
    assert tr["demand"].tolist() == DEMAND[1:]                    # each row serves d_{t}
    for c in ("reward", "r_cost", "r_sla", "r_over", "r_change", "r_drop", "cpu_util", "required_servers"):
        assert c in tr
    assert np.allclose(tr[["r_cost", "r_sla", "r_over", "r_change", "r_drop"]].sum(axis=1), tr["reward"])


def test_futile_requests_counted():
    tr = rollout(Scripted([ACTION_UP, ACTION_UP, ACTION_DOWN]), CloudAutoscalingEnv(), "custom",
                 demand=[100.0, 100.0, 100.0, 100.0], initial_servers=20)
    m = episode_metrics(tr)
    assert (m["futile_requests"], m["scaling_actions"], m["scale_downs"]) == (2, 1, 1)


def test_reversals_count_changes_undone_on_the_next_step():
    """Module 7 oscillation metric. n: 10 -> 11, 10, 9, 10, 10, 11 (deltas +1 -1 -1 +1 0 +1)."""
    acts = [ACTION_UP, ACTION_DOWN, ACTION_DOWN, ACTION_UP, ACTION_HOLD, ACTION_UP]
    tr = rollout(Scripted(acts), CloudAutoscalingEnv(), "custom", demand=[500.0] * 7, initial_servers=10)
    m = episode_metrics(tr)
    assert tr["servers"].tolist() == [11, 10, 9, 10, 10, 11]
    assert (m["scaling_actions"], m["reversals"]) == (5, 2)            # +1/-1 at t=2, -1/+1 at t=4
    assert m["reversal_pct"] == pytest.approx(40.0)
    assert episode_metrics(hand_trace())["reversals"] == 0             # 0 -1 -1 -1: no reversal
    still = rollout(Scripted([ACTION_HOLD] * 3), CloudAutoscalingEnv(), "custom", demand=[500.0] * 4,
                    initial_servers=10)
    assert episode_metrics(still)["reversal_pct"] == 0.0               # no change -> 0, not NaN


def test_cpu_util_is_capped_at_100_percent():
    tr = rollout(Scripted([ACTION_HOLD]), CloudAutoscalingEnv(), "custom", demand=[50.0, 500.0], initial_servers=1)
    m = episode_metrics(tr)
    assert tr["cpu_util"].iloc[0] == pytest.approx(5.0) and m["mean_cpu_util"] == 1.0 and m["p95_cpu_util"] == 1.0


# ----------------------------------------------------------------- consistency with the env
@pytest.mark.parametrize("preset", list(REWARD_PRESETS))
def test_harness_return_equals_manual_env_loop_and_preset_recomputation(preset):
    env = CloudAutoscalingEnv(EnvConfig(reward_preset=preset))
    pol = CPUThresholdPolicy(cluster=CL)
    for sc in SCENARIOS:
        obs, info = env.reset(options={"scenario": sc, "workload_seed": SEED})
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(pol.act(obs, info))
            total += r
            done = term or trunc
        m = episode_metrics(rollout(pol, env, sc, SEED))
        assert m["return_env"] == pytest.approx(total)
        assert m[f"return_{preset}"] == pytest.approx(m["return_env"])


def test_metrics_match_raw_outcome_counts():
    env = CloudAutoscalingEnv()
    tr = rollout(RandomPolicy(3), env, "spike", SEED)
    m = episode_metrics(tr)
    assert m["sla_steps"] == int((tr["cpu_util"] > 0.85 + 1e-9).sum())
    assert m["under_steps"] == int((tr["dropped"] > 0).sum())
    assert m["scaling_actions"] == int(tr["scaled"].sum())
    assert m["mean_servers"] == pytest.approx(tr["servers"].mean())
    assert 0.0 <= m["mean_cpu_util"] <= m["p95_cpu_util"] <= 1.0


def test_static_max_has_zero_sla_on_every_eval_trace():
    """Feasibility end to end through the harness: N_max never violates (R4)."""
    res = evaluate(StaticPolicy(20, CL), CloudAutoscalingEnv(), SCENARIOS, eval_seeds(5))
    assert (res.episodes["sla_steps"] == 0).all() and (res.episodes["dropped_pct"] == 0).all()
    assert (res.episodes["mean_servers"] == 20).all()


# ----------------------------------------------------------------- evaluate / summarize
def test_evaluate_defaults_use_eval_seeds_only():
    res = evaluate(CPUThresholdPolicy(cluster=CL), CloudAutoscalingEnv(), scenarios=("low",))
    ep = res.episodes
    assert len(ep) == 10 and ep["workload_seed"].tolist() == eval_seeds(10)
    assert (ep["workload_seed"] >= EVAL_SEED_BASE).all() and (ep["policy"] == "threshold").all()
    assert set(METRICS) <= set(ep) and {f"return_{p}" for p in REWARD_PRESETS} <= set(ep)


def test_policies_see_identical_traces_and_results_are_reproducible():
    env = CloudAutoscalingEnv()
    pols = make_baselines(ProjectConfig())
    keep = [("peak", SEED), ("spike", SEED + 1)]
    r1 = evaluate_many(pols, env, ("peak", "spike"), eval_seeds(2), keep_traces=keep)
    r2 = evaluate_many(pols, env, ("peak", "spike"), eval_seeds(2), keep_traces=keep)
    pd.testing.assert_frame_equal(r1.episodes, r2.episodes)
    assert len(r1.traces) == 8
    for sc, k in keep:
        d = generate_workload(sc, T + 1, k)[1:]
        for name in pols:
            assert np.array_equal(r1.traces[(name, sc, k)]["demand"].to_numpy(), d)


def test_trace_dir_writes_csv(tmp_path):
    res = evaluate(CPUThresholdPolicy(cluster=CL), CloudAutoscalingEnv(), ("low",), [SEED],
                   keep_traces=True, trace_dir=tmp_path)
    f = tmp_path / f"threshold__low__{SEED}.csv"
    assert f.exists()
    pd.testing.assert_frame_equal(pd.read_csv(f), res.traces[("threshold", "low", SEED)], check_dtype=False)


def test_summarize_means_counts_and_overall_rows():
    res = evaluate_many({"a": CPUThresholdPolicy(cluster=CL), "b": StaticPolicy(20, CL)},
                        CloudAutoscalingEnv(), ("low", "peak"), eval_seeds(3))
    s = summarize(res.episodes)
    assert set(s["scenario"]) == {"low", "peak", "all"} and len(s) == 6
    row = s[(s.policy == "a") & (s.scenario == "low")].iloc[0]
    ep = res.episodes[(res.episodes.policy == "a") & (res.episodes.scenario == "low")]
    assert row["episodes"] == 3
    assert row["sla_pct_mean"] == pytest.approx(ep["sla_pct"].mean())
    assert row["mean_servers_std"] == pytest.approx(ep["mean_servers"].std(ddof=1))
    allrow = s[(s.policy == "a") & (s.scenario == "all")].iloc[0]
    assert allrow["episodes"] == 6
    assert allrow["return_balanced_mean"] == pytest.approx(res.episodes[res.episodes.policy == "a"]["return_balanced"].mean())


def test_env_from_project_config_matches_default_env():
    a = rollout(CPUThresholdPolicy(cluster=CL), env_from_config(ProjectConfig()), "peak", SEED)
    b = rollout(CPUThresholdPolicy(cluster=CL), CloudAutoscalingEnv(), "peak", SEED)
    pd.testing.assert_frame_equal(a, b)


def test_rollout_requires_seed_or_demand():
    with pytest.raises(ValueError):
        rollout(CPUThresholdPolicy(cluster=CL), CloudAutoscalingEnv(), "peak")


@pytest.mark.parametrize("kw", [{"n_seeds": 0}, {"n_seeds": 2.5}, {"n_seeds": True}, {"scenarios": ()},
                                {"scenarios": ("flood",)}, {"scenarios": ("low", "low")}])
def test_evaluation_config_invalid(kw):
    with pytest.raises(ValueError):
        EvaluationConfig(**kw)


def test_evaluation_config_seeds_and_round_trip():
    c = EvaluationConfig.from_dict({"n_seeds": 3, "scenarios": ["peak"]})
    assert c.seeds == eval_seeds(3) and c.scenarios == ("peak",)
    assert EvaluationConfig.from_dict(c.to_dict()) == c
    with pytest.raises(ValueError):
        EvaluationConfig.from_dict({"n_seed": 3})
