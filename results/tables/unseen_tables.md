**Table 8.1 — Runner reproduces the Module 6/7 agents** (summary cells compared: scenario rows × metric mean/std columns, same training seeds and episodes)

| experiment | Module 6/7 file | cells | max abs difference | verdict |
|---|---|---|---|---|
| q_learning_balanced | /Users/spandanaerukulla/Projects/autoscale-rl/results/tables/q_learning_summary.csv | 6 × 30 | 2.22e-14 | identical |
| dqn_balanced | /Users/spandanaerukulla/Projects/autoscale-rl/results/tables/dqn_summary.csv | 6 × 34 | 1.11e-14 | identical |

**Table 8.2 — Unseen-workload test: results on the held-out scenario** (10 test traces; agents: mean ± std over 3 training seeds, each seed averaged over the traces; baselines: mean ± std over traces). The held-out agent never saw the scenario in training or validation.

| held-out scenario | policy | R balanced | SLA % | dropped % | mean servers | scaling actions | undone next step % |
|---|---|---|---|---|---|---|---|
| spike | DQN trained on all 5 | -151.2 ± 0.5 | 11.97 ± 0.26 | 6.18 ± 0.27 | 7.38 ± 0.12 | 87.4 ± 7.2 | 6 ± 1 |
| spike | DQN **spike unseen** | -151.8 ± 0.5 | 12.30 ± 0.37 | 6.31 ± 0.11 | 7.27 ± 0.07 | 108.5 ± 8.7 | 10 ± 3 |
| spike | Q-Learning trained on all 5 | -173.5 ± 4.5 | 16.31 ± 0.95 | 10.87 ± 2.77 | 7.51 ± 0.83 | 159.4 ± 78.2 | 43 ± 23 |
| spike | Q-Learning **spike unseen** | -184.5 ± 29.3 | 10.21 ± 4.24 | 4.61 ± 2.28 | 9.74 ± 2.67 | 134.0 ± 23.7 | 48 ± 1 |
| spike | threshold (no training) | -173.2 ± 25.0 | 7.99 ± 3.65 | 2.76 ± 1.39 | 9.99 ± 1.19 | 55.6 ± 25.4 | 5 ± 2 |
| spike | static_p95 pooled without spike | -226.2 ± 17.9 | 11.25 ± 6.49 | 0.74 ± 0.60 | 13.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| spike | static_p95 per-scenario (knows label) | -257.2 ± 8.3 | 2.78 ± 2.52 | 0.00 ± 0.00 | 16.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| peak | DQN trained on all 5 | -141.0 ± 1.4 | 2.00 ± 0.43 | 0.00 ± 0.00 | 9.25 ± 0.18 | 41.7 ± 11.9 | 5 ± 3 |
| peak | DQN **peak unseen** | -143.5 ± 3.0 | 3.48 ± 2.09 | 0.01 ± 0.01 | 9.05 ± 0.18 | 62.3 ± 17.3 | 13 ± 9 |
| peak | Q-Learning trained on all 5 | -161.1 ± 9.1 | 5.38 ± 4.69 | 1.95 ± 3.37 | 9.46 ± 0.60 | 140.0 ± 36.9 | 54 ± 9 |
| peak | Q-Learning **peak unseen** | -160.1 ± 10.1 | 1.75 ± 1.10 | 0.00 ± 0.01 | 10.24 ± 0.86 | 140.7 ± 13.4 | 60 ± 4 |
| peak | threshold (no training) | -170.8 ± 7.5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 11.81 ± 0.53 | 11.9 ± 5.5 | 0 ± 0 |
| peak | static_p95 pooled without peak | -197.3 ± 14.9 | 2.40 ± 4.63 | 0.01 ± 0.04 | 13.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| peak | static_p95 per-scenario (knows label) | -187.5 ± 18.5 | 4.34 ± 5.76 | 0.09 ± 0.27 | 12.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |

**Table 8.3 — Paired differences on the held-out traces** (held-out agent minus the named policy, per trace, agent averaged over its 3 seeds; 95 % t-interval over 10 traces; 'better' = traces where the held-out agent has strictly higher return / strictly fewer SLA steps; ties count as neither)

| held-out | agent | metric | vs | mean diff | median diff | 95 % CI of mean | better |
|---|---|---|---|---|---|---|---|
| spike | Q-Learning | ΔR | trained on all 5 | -11.0 | -14.1 | [-21.4, -0.7] | 2/10 |
| spike | Q-Learning | ΔR | threshold | -11.4 | -12.3 | [-16.9, -5.8] | 1/10 |
| spike | Q-Learning | ΔR | static pooled w/o | +41.7 | +42.4 | [+30.5, +52.9] | 10/10 |
| spike | Q-Learning | ΔSLA % | trained on all 5 | -6.10 | -4.22 | [-10.37, -1.83] | 9/10 |
| spike | Q-Learning | Δservers | trained on all 5 | +2.24 | +2.53 | [+1.45, +3.03] | — |
| spike | DQN | ΔR | trained on all 5 | -0.6 | -0.3 | [-1.6, +0.5] | 4/10 |
| spike | DQN | ΔR | threshold | +21.4 | +20.5 | [+16.0, +26.7] | 10/10 |
| spike | DQN | ΔR | static pooled w/o | +74.4 | +72.7 | [+63.9, +85.0] | 10/10 |
| spike | DQN | ΔSLA % | trained on all 5 | +0.34 | +0.29 | [-0.04, +0.71] | 3/10 |
| spike | DQN | Δservers | trained on all 5 | -0.11 | -0.11 | [-0.15, -0.08] | — |
| peak | Q-Learning | ΔR | trained on all 5 | +1.0 | -5.4 | [-13.0, +15.0] | 1/10 |
| peak | Q-Learning | ΔR | threshold | +10.7 | +9.6 | [+6.7, +14.7] | 10/10 |
| peak | Q-Learning | ΔR | static pooled w/o | +37.2 | +33.3 | [+28.3, +46.1] | 10/10 |
| peak | Q-Learning | ΔSLA % | trained on all 5 | -3.63 | -1.45 | [-8.91, +1.64] | 9/10 |
| peak | Q-Learning | Δservers | trained on all 5 | +0.78 | +0.67 | [+0.33, +1.23] | — |
| peak | DQN | ΔR | trained on all 5 | -2.5 | -1.5 | [-4.5, -0.6] | 1/10 |
| peak | DQN | ΔR | threshold | +27.3 | +27.7 | [+24.6, +29.9] | 10/10 |
| peak | DQN | ΔR | static pooled w/o | +53.8 | +53.0 | [+43.8, +63.7] | 10/10 |
| peak | DQN | ΔSLA % | trained on all 5 | +1.48 | +1.22 | [+0.71, +2.25] | 0/10 |
| peak | DQN | Δservers | trained on all 5 | -0.19 | -0.20 | [-0.22, -0.17] | — |

**Table 8.4 — Does removing a scenario from training hurt the scenarios that remain?** (the 4 seen scenarios pooled, 40 traces; mean ± std over training seeds; paired difference held-out − all-5 agent, 95 % t-interval over traces)

| agent | held out | metric | trained on all 5 | trained without | difference |
|---|---|---|---|---|---|
| Q-Learning | spike | R balanced | -138.2 ± 5.0 | -131.1 ± 1.8 | +7.2 [+2.7, +11.6] |
| Q-Learning | spike | SLA % | 3.67 ± 2.94 | 2.06 ± 1.04 | -1.61 [-3.30, +0.09] |
| Q-Learning | spike | servers | 8.36 ± 0.39 | 8.45 ± 0.19 | +0.08 [-0.08, +0.25] |
| DQN | spike | R balanced | -124.2 ± 0.7 | -124.1 ± 1.0 | +0.1 [-0.3, +0.5] |
| DQN | spike | SLA % | 1.43 ± 0.34 | 1.73 ± 0.62 | +0.30 [+0.18, +0.42] |
| DQN | spike | servers | 8.23 ± 0.14 | 8.09 ± 0.08 | -0.14 [-0.16, -0.12] |
| Q-Learning | peak | R balanced | -141.3 ± 3.1 | -142.5 ± 7.2 | -1.2 [-3.3, +1.0] |
| Q-Learning | peak | SLA % | 6.40 ± 1.98 | 4.50 ± 1.70 | -1.90 [-2.82, -0.97] |
| Q-Learning | peak | servers | 7.87 ± 0.38 | 8.43 ± 0.83 | +0.55 [+0.35, +0.76] |
| DQN | peak | R balanced | -126.8 ± 0.6 | -127.4 ± 0.5 | -0.6 [-1.1, -0.2] |
| DQN | peak | SLA % | 3.92 ± 0.34 | 4.54 ± 0.96 | +0.62 [+0.50, +0.74] |
| DQN | peak | servers | 7.77 ± 0.13 | 7.63 ± 0.15 | -0.14 [-0.16, -0.12] |

**Table 8.5 — Q-Learning: share of decisions on the held-out test traces made in states the agent never visited (or visited < 10 times) during training** (% of 2,880 decisions per training seed; mean over 3 seeds, max in brackets)

| scenario | Q-Learning | never visited % | < 10 visits % |
|---|---|---|---|
| spike | trained on all 5 | 0.00 (max 0.00) | 0.03 (max 0.07) |
| spike | spike unseen | 0.10 (max 0.24) | 0.27 (max 0.66) |
| peak | trained on all 5 | 0.00 (max 0.00) | 0.00 (max 0.00) |
| peak | peak unseen | 0.00 (max 0.00) | 0.00 (max 0.00) |
