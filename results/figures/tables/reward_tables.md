**Table 9.1 — The three reward presets (one factor: λ = w_sla = w_drop)**. Efficiency weights are the same in all presets. Exchange rate = server-steps one SLA-violation step is worth (λ·N_max / w_cost, N_max = 20). Checks: YAML presets = code presets (the weights used to re-score rollouts); max |return_env − return_<training preset>| over all agent test episodes = 9.7e-13.

| preset | w_sla (λ) | w_drop (λ) | w_cost / w_over / w_chg | server-steps per SLA step |
|---|---|---|---|---|
| cost_focused | 0.25 | 0.25 | 1 / 0.1 / 0.05 | 5 |
| balanced | 1 | 1 | 1 / 0.1 / 0.05 | 20 |
| sla_focused | 4 | 4 | 1 / 0.1 / 0.05 | 80 |

**Table 9.2 — What each training preset produces** (all 5 scenarios pooled, 50 test traces; agents: mean ± std over 3 training seeds, each seed averaged over the traces; baselines: mean ± std over traces. 'R own' = return under the preset the agent was trained with; returns under different presets are not comparable across rows — Table 9.3 compares them per column.)

| agent | trained under | R own | SLA % | dropped % | mean servers | over-prov. % | scaling actions/day | undone next step % |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | cost_focused (λ 0.25) | -102.0 ± 2.2 | 77.23 ± 2.99 | 62.57 ± 0.74 | 1.89 ± 0.10 | 0.1 ± 0.0 | 23.1 ± 6.5 | 21 ± 7 |
| Q-Learning | balanced (λ 1) | -145.3 ± 4.3 | 6.19 ± 2.52 | 2.98 ± 1.14 | 8.19 ± 0.42 | 0.5 ± 0.2 | 127.7 ± 23.0 | 48 ± 5 |
| Q-Learning | sla_focused (λ 4) | -167.9 ± 4.2 | 1.87 ± 0.31 | 0.87 ± 0.35 | 9.36 ± 0.54 | 1.8 ± 0.8 | 158.7 ± 23.7 | 52 ± 3 |
| DQN | cost_focused (λ 0.25) | -99.5 ± 1.4 | 67.24 ± 4.37 | 56.03 ± 4.05 | 2.32 ± 0.36 | 0.0 ± 0.0 | 16.9 ± 2.3 | 4 ± 2 |
| DQN | balanced (λ 1) | -129.6 ± 0.7 | 3.53 ± 0.32 | 1.24 ± 0.05 | 8.06 ± 0.14 | 0.3 ± 0.1 | 41.6 ± 7.8 | 5 ± 2 |
| DQN | sla_focused (λ 4) | -163.1 ± 9.8 | 3.41 ± 1.05 | 1.19 ± 0.06 | 8.10 ± 0.24 | 0.4 ± 0.1 | 53.7 ± 19.2 | 10 ± 8 |
| threshold (no training) | — | — | 1.74 ± 3.55 | 0.55 ± 1.26 | 10.20 ± 4.01 | 0.9 ± 1.8 | 18.9 ± 22.2 | 2 ± 4 |
| static_p95 pooled (one size for all scenarios) | — | — | 3.99 ± 5.99 | 0.15 ± 0.39 | 13.00 ± 0.00 | 27.6 ± 38.5 | 0.0 ± 0.0 | 0 ± 0 |
| static_p95 per-scenario (knows label) | — | — | 1.84 ± 3.35 | 0.02 ± 0.12 | 11.40 ± 4.50 | 16.9 ± 26.1 | 0.0 ± 0.0 | 0 ± 0 |

**Table 9.3 — Cross-scoring: trained under one preset (rows), scored under each preset (columns)** (pooled 50 test traces; every rollout is re-scored, so the rows are the same rollouts in every column; mean ± std over training seeds, baselines over traces). **Bold** = best of that agent's three trainings in the column; ★ = best policy overall in the column. Read down a column: scales differ between columns.

| agent | trained under | scored: cost_focused | scored: balanced | scored: sla_focused |
|---|---|---|---|---|
| Q-Learning | cost_focused (λ 0.25) | **-102.0 ± 2.2** | -322.7 ± 7.9 | -1205.4 ± 31.8 |
| Q-Learning | balanced (λ 1) | -129.7 ± 4.4 | **-145.3 ± 4.3** | -207.7 ± 29.1 |
| Q-Learning | sla_focused (λ 4) | -144.8 ± 6.6 | -149.4 ± 5.9 | **-167.9 ± 4.2** |
| DQN | cost_focused (λ 0.25) | **-99.5 ± 1.4** ★ | -294.7 ± 11.4 | -1075.5 ± 61.2 |
| DQN | balanced (λ 1) | -121.1 ± 1.4 | **-129.6 ± 0.7** ★ | -163.6 ± 2.3 |
| DQN | sla_focused (λ 4) | -122.2 ± 1.8 | -130.4 ± 0.7 | **-163.1 ± 9.8** ★ |
| threshold (no training) | — | -149.4 ± 57.7 | -153.5 ± 58.4 | -170.0 ± 71.8 |
| static_p95 pooled (one size for all scenarios) | — | -198.1 ± 10.9 | -206.8 ± 18.3 | -241.7 ± 68.2 |
| static_p95 per-scenario (knows label) | — | -170.4 ± 69.8 | -174.3 ± 72.2 | -190.3 ± 87.7 |

**Table 9.4 — Is the agent trained under preset B the best of its three trainings when scored under B?** (paired by test trace, each training averaged over its 3 seeds; 95 % t-interval over 50 traces; 'better' = traces where the own-preset training scores strictly higher; verdict per (agent, B): best = highest mean; tie = a competitor is higher but the interval includes 0; exception = a competitor is significantly higher)

| agent | scored under B | trained under | mean diff | median diff | 95 % CI | better | verdict |
|---|---|---|---|---|---|---|---|
| Q-Learning | cost_focused | cost_focused − balanced | +27.7 | +31.3 | [+21.9, +33.5] | 43/50 | **best** |
|  |  | cost_focused − sla_focused | +42.8 | +50.4 | [+35.2, +50.4] | 44/50 |  |
| Q-Learning | balanced | balanced − cost_focused | +177.4 | +203.5 | [+155.3, +199.5] | 49/50 | **best** |
|  |  | balanced − sla_focused | +4.1 | +7.5 | [+0.1, +8.1] | 38/50 |  |
| Q-Learning | sla_focused | sla_focused − cost_focused | +1037.6 | +1167.3 | [+908.2, +1166.9] | 50/50 | **best** |
|  |  | sla_focused − balanced | +39.9 | +14.9 | [+17.6, +62.1] | 45/50 |  |
| DQN | cost_focused | cost_focused − balanced | +21.6 | +25.3 | [+17.4, +25.9] | 44/50 | **best** |
|  |  | cost_focused − sla_focused | +22.7 | +25.7 | [+18.5, +26.9] | 47/50 |  |
| DQN | balanced | balanced − cost_focused | +165.1 | +195.4 | [+139.7, +190.4] | 49/50 | **best** |
|  |  | balanced − sla_focused | +0.8 | +0.6 | [+0.4, +1.2] | 37/50 |  |
| DQN | sla_focused | sla_focused − cost_focused | +912.4 | +1073.2 | [+771.8, +1052.9] | 50/50 | **best** |
|  |  | sla_focused − balanced | +0.5 | +0.4 | [-1.4, +2.4] | 26/50 |  |

**Table 9.5 — Each agent trained under preset B against the baselines, scored under B** (paired by trace; pooled: mean and 95 % t-interval over 50 traces, 'better' = traces with strictly higher return; per scenario: mean paired difference over its 10 traces)

| scored under B | agent (trained under B) | vs | pooled diff [95 % CI] | better | Δ steady | Δ gradual | Δ spike | Δ peak | Δ low |
|---|---|---|---|---|---|---|---|---|---|
| cost_focused | Q-Learning (cost) | threshold | +47.4 [+38.4, +56.4] | 41/50 | +63.7 | +72.3 | +48.9 | +57.9 | -5.7 |
| cost_focused | Q-Learning (cost) | static_p95_pooled | +96.1 [+85.4, +106.7] | 50/50 | +68.8 | +70.4 | +96.2 | +79.3 | +165.6 |
| cost_focused | DQN (cost) | threshold | +49.9 [+41.3, +58.5] | 48/50 | +62.2 | +78.6 | +47.9 | +58.1 | +2.7 |
| cost_focused | DQN (cost) | static_p95_pooled | +98.6 [+87.3, +109.9] | 50/50 | +67.3 | +76.8 | +95.3 | +79.4 | +174.1 |
| balanced | Q-Learning (balanced) | threshold | +8.2 [+2.0, +14.4] | 36/50 | +11.1 | +21.0 | -0.3 | +9.7 | -0.3 |
| balanced | Q-Learning (balanced) | static_p95_pooled | +61.5 [+44.7, +78.3] | 47/50 | +16.2 | +32.6 | +52.8 | +36.2 | +169.7 |
| balanced | DQN (balanced) | threshold | +23.9 [+18.7, +29.1] | 48/50 | +23.6 | +42.2 | +21.9 | +29.8 | +2.1 |
| balanced | DQN (balanced) | static_p95_pooled | +77.2 [+62.5, +91.9] | 50/50 | +28.7 | +53.8 | +75.0 | +56.3 | +172.1 |
| sla_focused | Q-Learning (SLA) | threshold | +2.1 [-3.2, +7.4] | 31/50 | +3.6 | +17.2 | -19.3 | +4.0 | +5.1 |
| sla_focused | Q-Learning (SLA) | static_p95_pooled | +73.9 [+55.1, +92.6] | 47/50 | +8.7 | +82.6 | +56.8 | +51.2 | +170.1 |
| sla_focused | DQN (SLA) | threshold | +6.9 [-0.2, +13.9] | 39/50 | +6.8 | +27.7 | -16.8 | +12.9 | +3.7 |
| sla_focused | DQN (SLA) | static_p95_pooled | +78.6 [+60.3, +96.9] | 47/50 | +11.9 | +93.1 | +59.3 | +60.2 | +168.6 |

**Table 9.6 — Operating point per scenario: SLA % / mean servers** (10 test traces per scenario; agents: mean over 3 training seeds)

| agent | trained under | steady | gradual | spike | peak | low |
|---|---|---|---|---|---|---|
| Q-Learning | cost | 97.4 / 1.39 | 88.9 / 2.46 | 87.9 / 1.73 | 93.4 / 1.56 | 18.6 / 2.34 |
| Q-Learning | balanced | 2.0 / 10.91 | 6.6 / 10.17 | 16.3 / 7.51 | 5.4 / 9.46 | 0.7 / 2.91 |
| Q-Learning | SLA | 0.1 / 11.61 | 0.3 / 11.52 | 8.6 / 9.92 | 0.3 / 10.71 | 0.1 / 3.02 |
| DQN | cost | 93.6 / 1.75 | 89.1 / 1.91 | 72.8 / 2.68 | 75.8 / 2.65 | 5.0 / 2.59 |
| DQN | balanced | 1.3 / 10.62 | 1.6 / 10.21 | 12.0 / 7.38 | 2.0 / 9.25 | 0.8 / 2.85 |
| DQN | SLA | 1.8 / 10.58 | 1.7 / 10.20 | 11.3 / 7.53 | 1.9 / 9.27 | 0.4 / 2.92 |
| threshold | — | 0.0 / 12.64 | 0.1 / 13.52 | 8.0 / 9.99 | 0.0 / 11.81 | 0.6 / 3.02 |
| static_p95_pooled | — | 0.0 / 13.00 | 6.3 / 13.00 | 11.2 / 13.00 | 2.4 / 13.00 | 0.0 / 13.00 |

**Table 9.7 — Reference allocations on the same test traces, scored under each preset** (mean over 50 traces; computed with the simulator directly, step 0 counted as 'hold'). Under cost_focused the cheapest cluster beats the zero-violation oracle: that preset's optimum is to under-serve.

| allocation | SLA % | dropped % | mean servers | R cost_focused | R balanced | R sla_focused |
|---|---|---|---|---|---|---|
| oracle: required(d_t), clairvoyant (not a policy) | 0.00 | 0.00 | 7.35 | -110.7 | -110.7 | -110.7 |
| lag1: required(d_{t−1}), one step late | 16.78 | 0.47 | 7.35 | -122.9 | -159.5 | -305.8 |
| static_min: 1 server all day | 99.59 | 75.28 | 1.00 | -106.5 | -382.9 | -1488.3 |
| Q-Learning trained under cost_focused (Table 9.3) | 77.23 | 62.57 | 1.89 | -102.0 | -322.7 | -1205.4 |
| DQN trained under cost_focused (Table 9.3) | 67.24 | 56.03 | 2.32 | -99.5 | -294.7 | -1075.5 |
