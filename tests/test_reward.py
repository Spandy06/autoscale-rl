"""Tests for autoscale_rl.reward (Module 3)."""

import math

import pytest

from autoscale_rl.config import ClusterConfig
from autoscale_rl.reward import (
    BREAKDOWN_KEYS,
    DEFAULT_PRESET,
    REWARD_PRESETS,
    RewardConfig,
    compute_reward,
    load_reward_config,
    load_reward_presets,
    reward_preset,
    sla_exchange_rate,
)
from autoscale_rl.simulator import ACTION_DOWN, ACTION_HOLD, ACTION_UP, SimulatorConfig, simulate_step

CL = ClusterConfig()
SIM = SimulatorConfig()
W = RewardConfig(w_cost=2.0, w_sla=3.0, w_over=0.5, w_chg=0.25, w_drop=4.0)


def step(n, d):
    return simulate_step(n, d, CL, SIM)


# ----------------------------------------------------------------- formula
def test_formula_term_by_term_overload():
    o = step(5, 700.0)  # util 1.4, sla, dropped 200
    r, b = compute_reward(o, ACTION_UP, W)
    assert b["cost"] == pytest.approx(-2.0 * 5 / 20)
    assert b["sla"] == pytest.approx(-3.0)
    assert b["over"] == 0.0
    assert b["change"] == pytest.approx(-0.25)
    assert b["drop"] == pytest.approx(-4.0 * 200 / 1700)
    assert r == pytest.approx(-0.5 - 3.0 - 0.25 - 4.0 * 200 / 1700)
    assert b["total"] == r


def test_formula_over_provisioned_hold():
    r, b = compute_reward(step(2, 50.0), ACTION_HOLD, W)
    assert b == pytest.approx({"cost": -0.2, "sla": 0.0, "over": -0.5, "change": 0.0,
                               "drop": 0.0, "total": -0.7})
    assert r == pytest.approx(-0.7)


def test_breakdown_keys_and_sum():
    for n, d in [(1, 0.0), (5, 700.0), (10, 900.0), (20, 100.0)]:
        for a in (0, 1, 2):
            r, b = compute_reward(step(n, d), a, W)
            assert tuple(b) == BREAKDOWN_KEYS
            assert sum(v for k, v in b.items() if k != "total") == pytest.approx(r)
            assert r <= 0.0 and all(v <= 0.0 for v in b.values())


def test_zero_weights_give_zero_reward():
    z = RewardConfig(0, 0, 0, 0, 0)
    for n, d, a in [(5, 700.0, 2), (2, 50.0, 0), (10, 500.0, 1)]:
        r, b = compute_reward(step(n, d), a, z)
        assert r == 0.0 and all(v == 0.0 for v in b.values())
        assert not any(math.copysign(1.0, v) < 0 for v in b.values())  # no -0.0


def test_default_config_is_balanced():
    assert compute_reward(step(5, 700.0), 1)[0] == compute_reward(step(5, 700.0), 1, REWARD_PRESETS["balanced"])[0]
    assert RewardConfig() == REWARD_PRESETS[DEFAULT_PRESET]


def test_invalid_action_raises():
    with pytest.raises(ValueError):
        compute_reward(step(5, 100.0), 3, W)


# ----------------------------------------------------------------- monotonicity
def test_violation_never_increases_reward():
    # Same servers and action; a violating step vs a non-violating one (no drops in either).
    for preset in REWARD_PRESETS.values():
        ok, _ = compute_reward(step(10, 800.0), ACTION_HOLD, preset)
        bad, _ = compute_reward(step(10, 900.0), ACTION_HOLD, preset)
        assert bad < ok


def test_more_servers_never_decreases_cost_penalty():
    for preset in list(REWARD_PRESETS.values()) + [W]:
        costs = [compute_reward(step(n, 500.0), ACTION_HOLD, preset)[1]["cost"] for n in range(1, 21)]
        assert all(c2 <= c1 for c1, c2 in zip(costs, costs[1:]))


def test_hold_never_penalised_for_churn():
    for preset in list(REWARD_PRESETS.values()) + [W]:
        for n, d in [(1, 0.0), (10, 900.0), (20, 1600.0)]:
            assert compute_reward(step(n, d), ACTION_HOLD, preset)[1]["change"] == 0.0
            assert compute_reward(step(n, d), ACTION_UP, preset)[1]["change"] == -preset.w_chg
            assert compute_reward(step(n, d), ACTION_DOWN, preset)[1]["change"] == -preset.w_chg


# ----------------------------------------------------------------- presets
def test_presets_one_factor_design():
    c, b, s = (REWARD_PRESETS[k] for k in ("cost_focused", "balanced", "sla_focused"))
    assert c.w_sla < b.w_sla < s.w_sla
    assert c.w_drop < b.w_drop < s.w_drop
    for p in (c, b, s):
        assert (p.w_cost, p.w_over, p.w_chg) == (1.0, 0.1, 0.05)
        assert p.w_drop == p.w_sla


def test_exchange_rates():
    rates = [sla_exchange_rate(REWARD_PRESETS[k], CL) for k in ("cost_focused", "balanced", "sla_focused")]
    assert rates == pytest.approx([5.0, 20.0, 80.0])
    assert sla_exchange_rate(RewardConfig(w_cost=0.0), CL) == math.inf


def test_reward_preset_lookup():
    assert reward_preset("sla_focused") is REWARD_PRESETS["sla_focused"]
    with pytest.raises(ValueError):
        reward_preset("aggressive")


# ----------------------------------------------------------------- config / YAML
@pytest.mark.parametrize("bad", [{"w_cost": -1}, {"w_sla": math.nan}, {"w_over": math.inf},
                                 {"w_chg": "0.1"}, {"w_drop": True}])
def test_invalid_weights_raise(bad):
    with pytest.raises(ValueError):
        RewardConfig(**bad)


def test_unknown_weight_key_raises():
    with pytest.raises(ValueError):
        RewardConfig.from_dict({"w_cots": 1.0})


def test_yaml_presets_match_code():
    presets, default = load_reward_presets()
    assert presets == REWARD_PRESETS and default == DEFAULT_PRESET
    assert load_reward_config() == REWARD_PRESETS["balanced"]
    assert load_reward_config(preset="cost_focused") == REWARD_PRESETS["cost_focused"]
    with pytest.raises(ValueError):
        load_reward_config(preset="nope")


@pytest.mark.parametrize("text", [
    "reward: {presets: {a: {w_cost: 1, w_slaa: 1}}}",            # unknown weight
    "reward: {presets: {a: {w_cost: 1}}, extra: 1}",              # unknown section key
    "reward: {presets: {a: {w_cost: 1}}, default_preset: b}",     # default not in presets
    "reward: {presets: {}}",                                       # empty
    "rewards: {presets: {a: {}}}",                                 # unknown top level
])
def test_bad_yaml_raises(tmp_path, text):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_reward_presets(p)
