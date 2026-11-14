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
