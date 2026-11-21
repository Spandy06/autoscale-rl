# Contributions and Attribution

Reference repository: rah-ds/Cloud-Autoscaling-using-RL @ `7b2eed4` (MIT License,
see `THIRD_PARTY_NOTICES.md`).

Categories:
- **Original** — written for this project.
- **Referenced** — idea taken from the reference repo; no code copied.
- **Adapted** — code from the reference repo, substantially modified (file header names source and changes).
- **Reused** — code from the reference repo with only minor edits.

| File | Category | Notes |
|---|---|---|
| `autoscale_rl/config.py` | Original | Typed cluster/workload config with validation and YAML loading |
| `autoscale_rl/workloads.py` | Original + Referenced | Five proposal scenarios, feasibility cap, seeded RNG, train/eval seed split. `spike` scenario idea referenced from `src/env_configs.py::make_bursty_workload`; reimplemented with additive, non-overlapping bursts kept within the feasible range |
| `configs/default.yaml` | Original | |
| `scripts/plot_workloads.py` | Original | |
| `tests/test_config.py`, `tests/test_workloads.py` | Original | |

## Deliberate differences from the reference repo (workloads)

| Reference repo | This project | Why |
|---|---|---|
| One sine+noise+spike trace, regenerated with a fixed global seed, so every episode is identical | Fresh trace per episode from `np.random.default_rng(seed)`; nothing touches global RNG | Agents must learn a policy, not memorize one trace |
| Smooth / bursty / seasonal transforms | Steady / gradual / spike / peak / low, as listed in the proposal | Matches the proposal's scenarios |
| Bursts multiply demand 3–7x, then clip at 1.0 (flat-topped spikes) | Additive bursts capped at 95% of the feasible maximum | SLA violations stay avoidable, so they measure policy quality |
| No train/test separation | Training seeds `< 2^30`, evaluation seeds `>= 2^30`; `exclude=` holds out a scenario | Enables the "unseen workload" research question |

## Module 3 — simulator and reward (2026-11-14)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/simulator.py | Original | Cluster dynamics, action encoding, StepOutcome |
| autoscale_rl/reward.py | Original (structure referenced) | Idea of separate cost/SLA/low-util/change components referenced from rah-ds/Cloud-Autoscaling-using-RL (MIT) @ 7b2eed4, src/agent/cloud_autoscaling_env.py; no code copied; configurable weights, penalties only |
| configs/simulator_reward.yaml | Original | Simulator settings and three reward presets |
| scripts/check_simulator.py | Original | Calibration table |
| tests/test_simulator.py, tests/test_reward.py | Original | 84 tests |

## Module 4 — environment and observation (2026-11-14)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/observation.py | Original | Continuous observation, Q-Learning discretiser of the same vector (R3). Repo's 3-bucket state was examined (src/agent/cloud_autoscaling_env.py @ 7b2eed4); not reused |
| autoscale_rl/env.py | Original | Gymnasium env composing workloads, simulator, reward; reset options for training/eval/hold-out |
| autoscale_rl/simulator.py | Original (modified) | YAML may contain an `env:` section |
| configs/simulator_reward.yaml | Original (modified) | `env:` section |
| scripts/check_env.py | Original | check_env, reference rollouts, discretiser coverage, speed, figures |
| tests/test_observation.py, tests/test_env.py | Original | 80 tests |

## Module 5 — config merge, policy interface, baselines, evaluation harness (2026-11-16)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/config.py | Original (modified) | `ProjectConfig` now holds every section (simulator, reward, env, baselines, evaluation) with cross-section validation; lazy section imports |
| configs/default.yaml | Original (modified) | Single project config; absorbs the retired `configs/simulator_reward.yaml` |
| configs/simulator_reward.yaml | Removed | Content moved unchanged into `default.yaml` |
| autoscale_rl/env_config.py | Original (moved) | `EnvConfig` moved unchanged from `env.py` so config loading needs no gymnasium |
| autoscale_rl/env.py | Original (modified) | Re-exports `EnvConfig`; `env_from_config`; `make_env` honours all YAML sections |
| autoscale_rl/simulator.py, autoscale_rl/reward.py | Original (modified) | YAML loaders read `default.yaml`; `RewardSettings` for the reward section |
| autoscale_rl/policies/base.py | Original | `Policy` protocol / `BasePolicy`: `act(obs, info)`, `reset(info)`, `start_servers(scenario)` |
| autoscale_rl/policies/baselines.py | Original (idea referenced) | CPU-threshold, static (fixed / fitted on training traces), random. Threshold idea referenced from `ThresholdPolicy` in rah-ds/Cloud-Autoscaling-using-RL (MIT) @ 7b2eed4 (acts on a utilisation bucket there); no code copied; this one acts on the real CPU value and respects server bounds |
| autoscale_rl/evaluation.py | Original | Rollout, all E9 metrics, `evaluate`, `evaluate_many`, `summarize`, per-step trace CSVs |
| scripts/evaluate_baselines.py | Original | Baseline tables E–G and four figures |
| scripts/check_simulator.py | Original (modified) | `--config` help text only |
| pyproject.toml | Original (modified) | Automatic package discovery (`autoscale_rl*`), needed for the `policies` subpackage |
| tests/test_config.py | Original (modified) | +21 tests for the merged config |
| tests/test_policies.py, tests/test_evaluation.py | Original | 46 + 22 tests |

## Module 6 — Q-Learning agent and training loop (2026-11-17)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/agents/q_learning.py | Adapted | From `src/agent/q_learning_agent.py::QLearningAgent` in rah-ds/Cloud-Autoscaling-using-RL (MIT) @ 7b2eed4. Kept: Q-table (state × action), tabular update, ε-greedy, save/load, greedy-policy extraction. Changed: bootstraps at truncation (only `terminated` drops γ max Q), state = `Discretizer` of the continuous observation (R3), own seeded RNG (no global `np.random.seed`), linear ε schedule, tie-break hold > up > down and untried actions skipped, `.npz` + JSON instead of pickle, Module 5 `act(obs, info)` interface. `QLearningConfig` is original |
| autoscale_rl/agents/__init__.py | Original | |
| autoscale_rl/training.py | Original (loop referenced) | Episode loop of `train_q_learning` in the same file was read; this one passes `terminated` (not `done`) to the learner, seeds the env once, logs E9-style stats from `info`, validates through the Module 5 harness on validation seeds. `TrainingConfig`, `validation_seeds` |
| autoscale_rl/config.py, configs/default.yaml | Original (modified) | `q_learning` and `training` sections |
| scripts/train_q_learning.py, scripts/tune_q_learning.py | Original | Training, test evaluation vs baselines, Tables I–M, 6 figures; gamma sweep on validation seeds |
| tests/test_q_learning.py, tests/test_training.py | Original | 48 tests |

## Module 7 — DQN agent (2026-11-17)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/agents/dqn.py | Adapted | From `src/agent/deep_rl_agents.py` (`QNetwork`, `ReplayBuffer`, `DQNAgent`) in rah-ds/Cloud-Autoscaling-using-RL (MIT) @ 7b2eed4. Kept: MLP Q-network, uniform experience replay, hard-updated target network, target r + γ(1−d) max Q_target, Adam, gradient-norm clipping, ε-greedy, state_dict save. Changed: buffer stores `terminated` only (truncation bootstraps), Module 6 learner interface + Module 5 `act(obs, info)`, 6-feature continuous observation, no global RNG (weights seeded inside `torch.random.fork_rng`, own NumPy RNG for exploration and sampling), NumPy ring buffer, `learning_starts` + `train_every`, Huber loss, linear ε shared with Q-Learning, CPU only, tie-break hold > up > down, `weights_only` load + JSON metadata checks |
| autoscale_rl/agents/dqn_config.py | Original | `DQNConfig` (torch-free so `load_config` never imports torch) |
| autoscale_rl/agents/__init__.py | Original (modified) | Exports `DQNConfig`; `DQNAgent`, `QNetwork`, `ReplayBuffer` loaded lazily |
| autoscale_rl/config.py, configs/default.yaml | Original (modified) | `dqn` section |
| autoscale_rl/evaluation.py | Original (modified) | New metrics `reversals`, `reversal_pct` (oscillation); existing metrics unchanged |
| scripts/tune_dqn.py, scripts/train_dqn.py | Original | lr × γ sweep on validation seeds; training, test comparison with Q-Learning and baselines, Tables P–V, 6 figures (helpers imported from `train_q_learning.py`) |
| tests/test_dqn.py | Original | 40 tests |
| tests/test_evaluation.py, tests/test_training.py | Original (modified) | +1 reversal test; section-order assertion now includes `dqn` |

## Module 8 — Experiment runner and unseen-workload test (2026-11-17)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/experiments.py | Original | `ExperimentSpec`, registry loader, per-experiment directories with spec fingerprint (no overwrite, resume), train → save → re-load → test per seed, baselines incl. static fitted without the held-out scenario, seed-level summaries, paired differences. No counterpart in the reference repository |
| configs/experiments.yaml | Original | Registry: in-distribution Q-Learning/DQN, `spike` and `peak` held out for each agent |
| scripts/run_experiments.py, scripts/report_unseen.py | Original | Runner CLI; Tables 8.1–8.5 and Figures 8.1–8.3 (plot helpers imported from `train_q_learning.py`) |
| tests/test_experiments.py | Original | 29 tests |
| README.md | Original (modified) | Module 8 commands and section |

## Module 9 — Reward-design study (2026-11-20)

| File | Category | Notes |
|---|---|---|
| configs/experiments.yaml | Original (modified) | 4 entries: `{q_learning,dqn}_{cost_focused,sla_focused}`; Module 8 entries unchanged |
| autoscale_rl/reward_study.py | Original | Study selection with one-factor check, YAML-vs-code preset guard, cross-scoring, paired diagonal check, exchange rates. The reference repository has one fixed reward and no reward study |
| scripts/report_reward_study.py | Original | Tables 9.1–9.7 and Figures 9.1–9.3 (plot helpers imported from `train_q_learning.py`) |
| autoscale_rl/experiments.py, scripts/run_experiments.py | Original (modified) | Fix: `run_experiments(..., baseline_holdouts=)`; the CLI passes every registry hold-out so `--only` no longer drops `static_p95_no_<x>` from `_baselines/`. Default behaviour unchanged |
| tests/test_reward_study.py | Original | 13 tests |
| README.md | Original (modified) | Module 9 commands and paragraph |

## Module 10 — Final figures and consolidated results (2026-11-20)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/report.py | Original | Consolidated summary (agents over training seeds, baselines over traces), paired differences, per-seed table, comparison with the module tables, check of quoted numbers. Reads results only |
| scripts/make_report_figures.py | Original | Report Figures 1–9 and Tables 1–8, A1–A3 from `results/`; reuses the plotting functions of `train_dqn.py`, `report_unseen.py`, `report_reward_study.py` |
| configs/report_claims.yaml | Original | 169 numbers quoted in Feature reports 5–9, each with the query that re-derives it |
| scripts/report_reward_study.py | Original (modified) | Figure 9.1: near-coincident points of one agent share one label (`label_groups`; fixes the overlapping "DQN λ 1 / λ 4" labels); optional `fig_title` on the three figure functions (default = the Module 9 titles). Tables unchanged |
| scripts/report_unseen.py | Original (modified) | `fig_bars`: optional `fig_title` (default = the Module 8 title); whiskers no longer drawn below zero for SLA % and servers. Tables unchanged |
| tests/test_report.py | Original | 10 tests |
| README.md | Original (modified) | Module 10 command and section; test count; Module 9 table range corrected to 9.1–9.7 |
| CONTRIBUTIONS.md | Original (modified) | This section; Module 9 table range corrected to 9.1–9.7 |

## Module 12 — Extras: cost-leaning reward and change penalty (2026-11-20)

| File | Category | Notes |
|---|---|---|
| autoscale_rl/reward.py | Original (modified) | `EXTRA_PRESETS` (`cost_leaning` λ 0.5; `balanced_chg` w_chg 0.2) and `KNOWN_PRESETS`; `reward_preset()` accepts both. `REWARD_PRESETS` (the study presets) unchanged |
| autoscale_rl/env_config.py | Original (modified) | `reward_preset` checked against `KNOWN_PRESETS` |
| autoscale_rl/config.py | Original (modified) | `extends: <file>` overlay with deep merge (`read_config_dict`); files without it load exactly as before |
| autoscale_rl/reward_study.py | Original (modified) | `check_preset_consistency` also accepts the extra presets when they equal the code definition; unchanged for configs/default.yaml |
| autoscale_rl/experiments.py | Original (modified) | `fingerprint_status` (new / same / CHANGED) for `--list` |
| autoscale_rl/extras.py | Original | Exact rescoring of logged episodes under any reward weights, rescoring check, paired metrics, setup check |
| configs/extras.yaml, configs/experiments_extras.yaml | Original | Overlay with the two presets; 4 extras experiments (same agents, seeds, episodes, hyper-parameters) |
| scripts/run_experiments.py | Original (modified) | `--no-baselines`; preset guard at start; `--list` shows `spec=`; summary line shows the own-preset return |
| scripts/make_report_figures.py | Original (modified) | Tables 9–10, A4–A5 and Figure 10 when the extras have run; claims checked on the summary extended with the extras. Tables 1–8 and A1–A3 unchanged |
| scripts/train_q_learning.py, scripts/train_dqn.py, scripts/report_reward_study.py | Original (modified) | `hour_axis`: rollout figures (report Figures 4, 5, 8; module Figures 6.4–6.5, 7.4–7.5, 9.2) have ticks every 3 h from 0 to 24. No number changes |
| tests/test_extras.py | Original | 15 tests |
| README.md | Original (modified) | Module 12 commands and paragraphs; test count 488 |
| CONTRIBUTIONS.md | Original (modified) | This section |
