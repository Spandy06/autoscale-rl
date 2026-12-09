**Table 1 — Experimental setup** (configs/default.yaml; identical for every experiment except the reward preset and the held-out scenario; the exchange rate is λ·N_max / w_cost)

| component | setting |
|---|---|
| Cluster | 1–20 identical servers, 100 req/s each; SLA violation when CPU load > 0.85; over-provisioned when load < 0.3 |
| Episode | one simulated day: 288 decisions of 5 min; traces capped at 0.95 × the largest demand 20 servers can serve within the SLA |
| Scenarios | steady, gradual, spike, peak, low |
| Actions | scale down / hold / scale up (one server per step, instant provisioning) |
| Observation | CPU load (clipped 2), servers / N_max, demand / D_max, demand change / D_max, time of day (sin, cos) |
| Reward | −w_cost·n/N_max − w_sla·1[SLA] − w_over·1[over-provisioned] − w_chg·1[scaled] − w_drop·dropped/D_max; w_cost 1, w_over 0.1, w_chg 0.05 in every preset |
| Reward presets | cost_focused: λ = w_sla = w_drop = 0.25 (one SLA-violation step = 5 server-steps); balanced: λ = w_sla = w_drop = 1 (one SLA-violation step = 20 server-steps); sla_focused: λ = w_sla = w_drop = 4 (one SLA-violation step = 80 server-steps) |
| CPU threshold | scale up if load > 0.75, down if load < 0.35 (not tuned) |
| Static plans | 95% quantile of the required servers on 20 training traces: per scenario (knows the label) or pooled over scenarios; static max = 20 |
| Q-Learning | 6 load bins × 20 server counts × 3 trend classes = 360 states; α 0.1, γ 0.9, ε 1→0.05 over 60%, 3000 episodes |
| DQN | MLP 6–64–64–3, huber loss, Adam lr 0.0003, γ 0.9, batch 64, replay 50,000, warm-up 1000, update every 4 steps, target copy every 250 updates, grad clip 10, ε 1→0.05 over 50%, 600 episodes |
| Seeds | training seeds [0, 1, 2] (traces sampled from [0, 2^30)); validation 2^30 + 2^20 + i, 2 per scenario (learning curves, γ / lr choice); test 2^30 + i, 10 per scenario = 50 traces (every reported number) |

**Table 2 — Consolidated results: every policy on the same test traces** (all 5 scenarios pooled, 50 traces; agents: mean ± std over 3 training seeds, each seed averaged over the traces; baselines: mean ± std over traces. Returns under the three presets come from the same rollouts; compare within a column. **Bold** = the preset the agent was trained under; ★ = best policy in the column. SLA % = share of 5-minute steps with CPU load above 0.85; undone % = scaling actions reversed on the next step.)

| policy | trained under | R cost_focused | R balanced | R sla_focused | SLA % | dropped % | mean servers | scaling actions/day | undone next step % |
|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | cost_focused | **-102.0 ± 2.2** | -322.7 ± 7.9 | -1205.4 ± 31.8 | 77.23 ± 2.99 | 62.57 ± 0.74 | 1.89 ± 0.10 | 23.1 ± 6.5 | 21 ± 7 |
| Q-Learning | balanced | -129.7 ± 4.4 | **-145.3 ± 4.3** | -207.7 ± 29.1 | 6.19 ± 2.52 | 2.98 ± 1.14 | 8.19 ± 0.42 | 127.7 ± 23.0 | 48 ± 5 |
| Q-Learning | sla_focused | -144.8 ± 6.6 | -149.4 ± 5.9 | **-167.9 ± 4.2** | 1.87 ± 0.31 | 0.87 ± 0.35 | 9.36 ± 0.54 | 158.7 ± 23.7 | 52 ± 3 |
| DQN | cost_focused | **-99.5 ± 1.4** ★ | -294.7 ± 11.4 | -1075.5 ± 61.2 | 67.24 ± 4.37 | 56.03 ± 4.05 | 2.32 ± 0.36 | 16.9 ± 2.3 | 4 ± 2 |
| DQN | balanced | -121.1 ± 1.4 | **-129.6 ± 0.7** ★ | -163.6 ± 2.3 | 3.53 ± 0.32 | 1.24 ± 0.05 | 8.06 ± 0.14 | 41.6 ± 7.8 | 5 ± 2 |
| DQN | sla_focused | -122.2 ± 1.8 | -130.4 ± 0.7 | **-163.1 ± 9.8** ★ | 3.41 ± 1.05 | 1.19 ± 0.06 | 8.10 ± 0.24 | 53.7 ± 19.2 | 10 ± 8 |
| CPU threshold (0.75 / 0.35) | — | -149.4 ± 57.7 | -153.5 ± 58.4 | -170.0 ± 71.8 | 1.74 ± 3.55 | 0.55 ± 1.26 | 10.20 ± 4.01 | 18.9 ± 22.2 | 2 ± 4 |
| static p95, per scenario (knows the label) | — | -170.4 ± 69.8 | -174.3 ± 72.2 | -190.3 ± 87.7 | 1.84 ± 3.35 | 0.02 ± 0.12 | 11.40 ± 4.50 | 0.0 ± 0.0 | 0 ± 0 |
| static p95, one size for all scenarios | — | -198.1 ± 10.9 | -206.8 ± 18.3 | -241.7 ± 68.2 | 3.99 ± 5.99 | 0.15 ± 0.39 | 13.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| static max (20 servers) | — | -302.8 ± 10.7 | -302.8 ± 10.7 | -302.8 ± 10.7 | 0.00 ± 0.00 | 0.00 ± 0.00 | 20.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| random | — | -182.5 ± 45.2 | -261.8 ± 65.6 | -579.1 ± 356.2 | 31.95 ± 29.06 | 12.23 ± 14.30 | 9.81 ± 4.17 | 185.1 ± 9.6 | 33 ± 4 |

**Table 3 — Resource use of every policy** (same 50 test traces and protocol as Table 2. CPU load = served load / capacity, capped at 1; over-provisioned = load < 0.30 above the minimum cluster; under-provisioned = demand dropped; excess / shortfall = servers above / below the smallest violation-free allocation; cost = server-steps per day at a notional price of 1)

| policy | trained under | mean CPU load | over-provisioned steps % | under-provisioned steps % | excess servers | shortfall servers | cost (server-steps/day) |
|---|---|---|---|---|---|---|---|
| Q-Learning | cost_focused | 0.91 ± 0.02 | 0.1 ± 0.0 | 75.3 ± 2.6 | 0.10 ± 0.02 | 5.53 ± 0.09 | 545 ± 30 |
| Q-Learning | balanced | 0.67 ± 0.03 | 0.5 ± 0.2 | 3.6 ± 1.9 | 1.15 ± 0.35 | 0.28 ± 0.12 | 2359 ± 120 |
| Q-Learning | sla_focused | 0.60 ± 0.03 | 1.8 ± 0.8 | 1.3 ± 0.4 | 2.12 ± 0.51 | 0.09 ± 0.03 | 2695 ± 155 |
| DQN | cost_focused | 0.88 ± 0.01 | 0.0 ± 0.0 | 63.8 ± 4.8 | 0.10 ± 0.04 | 5.12 ± 0.33 | 667 ± 102 |
| DQN | balanced | 0.69 ± 0.01 | 0.3 ± 0.1 | 1.8 ± 0.0 | 0.87 ± 0.13 | 0.14 ± 0.01 | 2322 ± 40 |
| DQN | sla_focused | 0.68 ± 0.02 | 0.4 ± 0.1 | 1.7 ± 0.0 | 0.90 ± 0.23 | 0.13 ± 0.01 | 2333 ± 70 |
| CPU threshold (0.75 / 0.35) | — | 0.56 ± 0.05 | 0.9 ± 1.8 | 1.1 ± 2.4 | 2.93 ± 1.55 | 0.07 ± 0.15 | 2937 ± 1155 |
| static p95, per scenario (knows the label) | — | 0.52 ± 0.12 | 16.9 ± 26.1 | 0.2 ± 1.3 | 4.10 ± 3.00 | 0.03 ± 0.07 | 3283 ± 1296 |
| static p95, one size for all scenarios | — | 0.45 ± 0.18 | 27.6 ± 38.5 | 1.0 ± 2.4 | 5.75 ± 2.75 | 0.08 ± 0.14 | 3744 ± 0 |
| static max (20 servers) | — | 0.29 ± 0.12 | 51.6 ± 37.2 | 0.0 ± 0.0 | 12.67 ± 2.76 | 0.00 ± 0.00 | 5760 ± 0 |
| random | — | 0.62 ± 0.22 | 18.0 ± 27.0 | 25.7 ± 26.0 | 3.81 ± 2.95 | 1.33 ± 1.58 | 2825 ± 1202 |

**Table 4 — Balanced return by scenario, with SLA % and mean servers** (agents trained under balanced; 10 test traces per scenario, 50 pooled; agents averaged over 3 training seeds; **bold** = best return in the column)

| policy | steady | gradual | spike | peak | low | all |
|---|---|---|---|---|---|---|
| DQN (balanced) | **-158.5** (1.3 %, 10.62) | **-153.5** (1.6 %, 10.21) | **-151.2** (12.0 %, 7.38) | **-141.0** (2.0 %, 9.25) | **-43.9** (0.8 %, 2.85) | **-129.6** (3.5 %, 8.06) |
| Q-Learning (balanced) | -171.0 (2.0 %, 10.91) | -174.7 (6.6 %, 10.17) | -173.5 (16.3 %, 7.51) | -161.1 (5.4 %, 9.46) | -46.3 (0.7 %, 2.91) | -145.3 (6.2 %, 8.19) |
| CPU threshold (0.75 / 0.35) | -182.1 (0.0 %, 12.64) | -195.6 (0.1 %, 13.52) | -173.2 (8.0 %, 9.99) | -170.8 (0.0 %, 11.81) | -45.9 (0.6 %, 3.02) | -153.5 (1.7 %, 10.20) |
| static p95, per scenario (knows the label) | -173.2 (0.1 %, 12.00) | -209.4 (1.8 %, 14.00) | -257.2 (2.8 %, 16.00) | -187.5 (4.3 %, 12.00) | -44.4 (0.2 %, 3.00) | -174.3 (1.8 %, 11.40) |
| static p95, one size for all scenarios | -187.2 (0.0 %, 13.00) | -207.3 (6.3 %, 13.00) | -226.2 (11.2 %, 13.00) | -197.3 (2.4 %, 13.00) | -216.0 (0.0 %, 13.00) | -206.8 (4.0 %, 13.00) |

**Table 5 — Paired differences in balanced return on identical test traces** (A − B per trace, agents averaged over their 3 training seeds; pooled: mean and 95 % t-interval over 50 traces, median, traces where A is strictly better; per scenario: mean over its 10 traces; positive = A better)

| A − B | pooled [95 % CI] | median | A better | Δ steady | Δ gradual | Δ spike | Δ peak | Δ low |
|---|---|---|---|---|---|---|---|---|
| DQN (balanced) − Q-Learning (balanced) | +15.7 [+11.5, +19.9] | +13.6 | 48/50 | +12.5 | +21.2 | +22.2 | +20.1 | +2.4 |
| DQN (balanced) − CPU threshold (0.75 / 0.35) | +23.9 [+18.7, +29.1] | +22.6 | 48/50 | +23.6 | +42.2 | +21.9 | +29.8 | +2.1 |
| Q-Learning (balanced) − CPU threshold (0.75 / 0.35) | +8.2 [+2.0, +14.4] | +9.7 | 36/50 | +11.1 | +21.0 | -0.3 | +9.7 | -0.3 |
| DQN (balanced) − static p95, per scenario (knows the label) | +44.7 [+33.3, +56.2] | +45.7 | 41/50 | +14.7 | +55.9 | +105.9 | +46.5 | +0.6 |
| DQN (balanced) − static p95, one size for all scenarios | +77.2 [+62.5, +91.9] | +58.8 | 50/50 | +28.7 | +53.8 | +75.0 | +56.3 | +172.1 |
| Q-Learning (balanced) − static p95, one size for all scenarios | +61.5 [+44.7, +78.3] | +42.4 | 47/50 | +16.2 | +32.6 | +52.8 | +36.2 | +169.7 |

**Table 6 — Unseen-workload test on the held-out scenario** (10 test traces of the held-out scenario; agents: mean ± std over 3 training seeds; baselines: over traces. Paired columns: the unseen agent minus the same agent trained on all 5 scenarios / minus the threshold, balanced return, 95 % t-interval over the 10 traces, traces strictly better)

| held out | policy | R balanced | SLA % | mean servers | unseen − all 5 | unseen − threshold |
|---|---|---|---|---|---|---|
| spike | DQN, trained on all 5 | -151.2 ± 0.5 | 11.97 ± 0.26 | 7.38 ± 0.12 |  |  |
| spike | DQN, **spike unseen** | -151.8 ± 0.5 | 12.30 ± 0.37 | 7.27 ± 0.07 | -0.6 [-1.6, +0.5] (4/10) | +21.4 [+16.0, +26.7] (10/10) |
| spike | Q-Learning, trained on all 5 | -173.5 ± 4.5 | 16.31 ± 0.95 | 7.51 ± 0.83 |  |  |
| spike | Q-Learning, **spike unseen** | -184.5 ± 29.3 | 10.21 ± 4.24 | 9.74 ± 2.67 | -11.0 [-21.4, -0.7] (2/10) | -11.4 [-16.9, -5.8] (1/10) |
| spike | CPU threshold | -173.2 ± 25.0 | 7.99 ± 3.65 | 9.99 ± 1.19 |  |  |
| spike | static p95 fitted without spike | -226.2 ± 17.9 | 11.25 ± 6.49 | 13.00 ± 0.00 |  |  |
| peak | DQN, trained on all 5 | -141.0 ± 1.4 | 2.00 ± 0.43 | 9.25 ± 0.18 |  |  |
| peak | DQN, **peak unseen** | -143.5 ± 3.0 | 3.48 ± 2.09 | 9.05 ± 0.18 | -2.5 [-4.5, -0.6] (1/10) | +27.3 [+24.6, +29.9] (10/10) |
| peak | Q-Learning, trained on all 5 | -161.1 ± 9.1 | 5.38 ± 4.69 | 9.46 ± 0.60 |  |  |
| peak | Q-Learning, **peak unseen** | -160.1 ± 10.1 | 1.75 ± 1.10 | 10.24 ± 0.86 | +1.0 [-13.0, +15.0] (1/10) | +10.7 [+6.7, +14.7] (10/10) |
| peak | CPU threshold | -170.8 ± 7.5 | 0.00 ± 0.00 | 11.81 ± 0.53 |  |  |
| peak | static p95 fitted without peak | -197.3 ± 14.9 | 2.40 ± 4.63 | 13.00 ± 0.00 |  |  |

**Table 7 — Reward-design study: each training (rows) scored under each preset (columns)** (50 pooled test traces; mean ± std over 3 training seeds, baselines over traces; compare within a column. **Bold** = best of that agent's three trainings; ★ = best policy in the column. Paired diagonal check (is the agent trained under B the best of its trainings under B?): Q-Learning scored under cost_focused: best; Q-Learning scored under balanced: best; Q-Learning scored under sla_focused: best; DQN scored under cost_focused: best; DQN scored under balanced: best; DQN scored under sla_focused: best.)

| agent | trained under | scored: cost_focused | scored: balanced | scored: sla_focused | SLA % | mean servers |
|---|---|---|---|---|---|---|
| Q-Learning | cost_focused (λ 0.25) | **-102.0 ± 2.2** | -322.7 ± 7.9 | -1205.4 ± 31.8 | 77.23 | 1.89 |
| Q-Learning | balanced (λ 1) | -129.7 ± 4.4 | **-145.3 ± 4.3** | -207.7 ± 29.1 | 6.19 | 8.19 |
| Q-Learning | sla_focused (λ 4) | -144.8 ± 6.6 | -149.4 ± 5.9 | **-167.9 ± 4.2** | 1.87 | 9.36 |
| DQN | cost_focused (λ 0.25) | **-99.5 ± 1.4** ★ | -294.7 ± 11.4 | -1075.5 ± 61.2 | 67.24 | 2.32 |
| DQN | balanced (λ 1) | -121.1 ± 1.4 | **-129.6 ± 0.7** ★ | -163.6 ± 2.3 | 3.53 | 8.06 |
| DQN | sla_focused (λ 4) | -122.2 ± 1.8 | -130.4 ± 0.7 | **-163.1 ± 9.8** ★ | 3.41 | 8.10 |
| CPU threshold (0.75 / 0.35) | — | -149.4 ± 57.7 | -153.5 ± 58.4 | -170.0 ± 71.8 | 1.74 | 10.20 |
| static p95, one size for all scenarios | — | -198.1 ± 10.9 | -206.8 ± 18.3 | -241.7 ± 68.2 | 3.99 | 13.00 |

**Table 8 — Reference allocations scored under each preset** (same 50 test traces, computed with the simulator directly). Under cost_focused one server all day (-106.5) beats the zero-violation oracle (-110.7): that reward's optimum is to under-serve.

| allocation | SLA % | dropped % | mean servers | R cost_focused | R balanced | R sla_focused |
|---|---|---|---|---|---|---|
| oracle: exactly the servers needed, clairvoyant (not a policy) | 0.00 | 0.00 | 7.35 | -110.7 | -110.7 | -110.7 |
| oracle one step late | 16.78 | 0.47 | 7.35 | -122.9 | -159.5 | -305.8 |
| one server all day | 99.59 | 75.28 | 1.00 | -106.5 | -382.9 | -1488.3 |
| Q-Learning trained under cost_focused | 77.23 | 62.57 | 1.89 | -102.0 | -322.7 | -1205.4 |
| DQN trained under cost_focused | 67.24 | 56.03 | 2.32 | -99.5 | -294.7 | -1075.5 |

**Table A1 — Every training seed** (all 50 test traces pooled; R own = return under the preset the agent was trained with; train time from the project machine's run log)

| experiment | preset / held out | seed | R own | SLA % | mean servers | scaling actions/day | undone % | train s |
|---|---|---|---|---|---|---|---|---|
| q_learning_balanced | balanced | 0 | -141.7 | 6.08 | 7.92 | 149.2 | 53 | 209 |
| q_learning_balanced | balanced | 1 | -150.1 | 8.76 | 7.98 | 103.4 | 43 | 207 |
| q_learning_balanced | balanced | 2 | -144.1 | 3.74 | 8.67 | 130.4 | 47 | 210 |
| dqn_balanced | balanced | 0 | -129.4 | 3.69 | 8.00 | 46.2 | 7 | 171 |
| dqn_balanced | balanced | 1 | -130.4 | 3.17 | 8.22 | 32.6 | 2 | 168 |
| dqn_balanced | balanced | 2 | -129.1 | 3.74 | 7.97 | 46.2 | 6 | 167 |
| q_learning_balanced_no_spike | balanced, no spike | 0 | -139.5 | 5.14 | 8.32 | 73.9 | 33 | 212 |
| q_learning_balanced_no_spike | balanced, no spike | 1 | -146.9 | 2.05 | 9.33 | 83.3 | 40 | 212 |
| q_learning_balanced_no_spike | balanced, no spike | 2 | -138.8 | 3.88 | 8.47 | 88.7 | 39 | 228 |
| dqn_balanced_no_spike | balanced, no spike | 0 | -130.5 | 4.41 | 7.85 | 70.6 | 15 | 187 |
| dqn_balanced_no_spike | balanced, no spike | 1 | -128.9 | 3.27 | 8.00 | 59.0 | 11 | 186 |
| dqn_balanced_no_spike | balanced, no spike | 2 | -129.5 | 3.85 | 7.93 | 59.9 | 12 | 185 |
| q_learning_balanced_no_peak | balanced, no peak | 0 | -151.8 | 2.26 | 9.63 | 108.3 | 52 | 360 |
| q_learning_balanced_no_peak | balanced, no peak | 1 | -137.6 | 5.06 | 7.97 | 108.0 | 47 | 366 |
| q_learning_balanced_no_peak | balanced, no peak | 2 | -148.6 | 4.53 | 8.78 | 144.3 | 55 | 391 |
| dqn_balanced_no_peak | balanced, no peak | 0 | -130.6 | 4.46 | 7.84 | 70.7 | 16 | 339 |
| dqn_balanced_no_peak | balanced, no peak | 1 | -131.6 | 5.43 | 7.81 | 44.7 | 4 | 196 |
| dqn_balanced_no_peak | balanced, no peak | 2 | -129.7 | 3.09 | 8.09 | 60.9 | 12 | 192 |
| q_learning_cost_focused | cost_focused | 0 | -101.0 | 74.69 | 1.95 | 24.3 | 23 | 215 |
| q_learning_cost_focused | cost_focused | 1 | -104.6 | 80.52 | 1.95 | 16.1 | 13 | 212 |
| q_learning_cost_focused | cost_focused | 2 | -100.4 | 76.48 | 1.77 | 29.0 | 25 | 215 |
| dqn_cost_focused | cost_focused | 0 | -98.0 | 71.49 | 1.91 | 19.4 | 6 | 178 |
| dqn_cost_focused | cost_focused | 1 | -99.8 | 62.76 | 2.58 | 15.1 | 2 | 181 |
| dqn_cost_focused | cost_focused | 2 | -100.7 | 67.47 | 2.46 | 16.1 | 2 | 179 |
| q_learning_sla_focused | sla_focused | 0 | -170.3 | 2.17 | 9.17 | 175.4 | 56 | 219 |
| q_learning_sla_focused | sla_focused | 1 | -163.0 | 1.90 | 8.94 | 169.2 | 51 | 220 |
| q_learning_sla_focused | sla_focused | 2 | -170.2 | 1.54 | 9.96 | 131.5 | 50 | 235 |
| dqn_sla_focused | sla_focused | 0 | -174.1 | 4.57 | 7.85 | 72.5 | 19 | 192 |
| dqn_sla_focused | sla_focused | 1 | -155.2 | 2.53 | 8.34 | 34.2 | 2 | 185 |
| dqn_sla_focused | sla_focused | 2 | -160.1 | 3.12 | 8.11 | 54.3 | 10 | 184 |

**Table A2 — Regenerated numbers vs the tables the earlier modules wrote** (`results/tables/`; cells = numeric cells present in both, rows matched on policy and scenario)

| check | file | rows | cells | max abs difference | verdict |
|---|---|---|---|---|---|
| Module 5 baselines (Tables E-G) | baselines_summary.csv | 24 | 672 | 5.7e-14 | identical |
| Module 6 Q-Learning (Tables I-M) | q_learning_summary.csv | 30 | 840 | 4.5e-13 | identical |
| Module 7 DQN (Tables P-V) | dqn_summary.csv | 36 | 1080 | 4.5e-13 | identical |
| Module 8 unseen workloads (Tables 8.1-8.5) | unseen_summary.csv | 102 | 2304 | 4.5e-13 | identical |
| Module 9 reward study (Tables 9.2-9.6) | reward_summary.csv | 54 | 1080 | 2.3e-13 | identical |
| Module 9 cross-scoring (Table 9.3) | reward_cross.csv | 6 | 42 | 1.4e-14 | identical |
| Module 9 reference allocations (Table 9.7) | reward_reference.csv | 150 | 900 | 2.3e-13 | identical |

**Table A3 — Numbers quoted in the feature reports, re-derived from results/** (`configs/report_claims.yaml`, 169 numbers; compared at the printed precision)

| module | ok | rounding tie | MISMATCH | missing |
|---|---|---|---|---|
| M5 | 26 | 0 | 0 | 0 |
| M6 | 27 | 1 | 0 | 0 |
| M7 | 35 | 0 | 0 | 0 |
| M8 | 24 | 0 | 0 | 0 |
| M9 | 56 | 0 | 0 | 0 |

Not ok:

| id | source | quoted | value | status | note |
|---|---|---|---|---|---|
| m6-p95-spike | FR6 Table 3 (and FR5 §8) | -257.1 | -257.15 | rounding tie |  |

**Table 9 — Cost-leaning reward (λ = w_sla = w_drop = 0.5) on the λ path** (50 pooled test traces; agents: mean ± std over 3 training seeds, baselines over traces. R cost_leaning = return under λ 0.5, derived exactly from the logged counts (Table A5). Under λ 0.5 one SLA-violation step costs 10 server-steps; the zero-violation oracle scores -110.7 and one server all day -198.6, so under-serving is no longer this reward's optimum. Paired under λ 0.5, own training minus the other training, 95 % CI, traces better: Q-Learning λ 0.5 − λ 0.25: +45.7 [+40.0, +51.4] (48/50); Q-Learning λ 0.5 − λ 1: +5.0 [+2.2, +7.8] (42/50); DQN λ 0.5 − λ 0.25: +41.1 [+34.8, +47.4] (49/50); DQN λ 0.5 − λ 1: +0.4 [-0.0, +0.9] (30/50).)

| agent | trained under | R cost_leaning | R balanced | SLA % | dropped % | under-provisioned % | mean servers | cost (server-steps/day) |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | cost_focused (λ 0.25) | -175.6 ± 4.1 | -322.7 ± 7.9 | 77.23 ± 2.99 | 62.57 ± 0.74 | 75.3 ± 2.6 | 1.89 ± 0.10 | 545 ± 30 |
| Q-Learning | **cost_leaning (λ 0.5)** | -129.9 ± 1.1 | -141.3 ± 1.2 | 7.02 ± 0.70 | 2.84 ± 0.07 | 2.7 ± 0.1 | 7.92 ± 0.10 | 2281 ± 28 |
| Q-Learning | balanced (λ 1) | -134.9 ± 3.1 | -145.3 ± 4.3 | 6.19 ± 2.52 | 2.98 ± 1.14 | 3.6 ± 1.9 | 8.19 ± 0.42 | 2359 ± 120 |
| Q-Learning | sla_focused (λ 4) | -146.3 ± 6.4 | -149.4 ± 5.9 | 1.87 ± 0.31 | 0.87 ± 0.35 | 1.3 ± 0.4 | 9.36 ± 0.54 | 2695 ± 155 |
| DQN | cost_focused (λ 0.25) | -164.6 ± 3.3 | -294.7 ± 11.4 | 67.24 ± 4.37 | 56.03 ± 4.05 | 63.8 ± 4.8 | 2.32 ± 0.36 | 667 ± 102 |
| DQN | **cost_leaning (λ 0.5)** | -123.5 ± 1.2 | -137.0 ± 4.6 | 7.79 ± 2.17 | 4.81 ± 0.65 | 4.2 ± 0.9 | 7.50 ± 0.12 | 2159 ± 36 |
| DQN | balanced (λ 1) | -123.9 ± 1.1 | -129.6 ± 0.7 | 3.53 ± 0.32 | 1.24 ± 0.05 | 1.8 ± 0.0 | 8.06 ± 0.14 | 2322 ± 40 |
| DQN | sla_focused (λ 4) | -124.9 ± 1.1 | -130.4 ± 0.7 | 3.41 ± 1.05 | 1.19 ± 0.06 | 1.7 ± 0.0 | 8.10 ± 0.24 | 2333 ± 70 |
| CPU threshold (0.75 / 0.35) | — | -150.8 ± 57.8 | -153.5 ± 58.4 | 1.74 ± 3.55 | 0.55 ± 1.26 | 1.1 ± 2.4 | 10.20 ± 4.01 | 2937 ± 1155 |
| static p95, one size for all scenarios | — | -201.0 ± 12.3 | -206.8 ± 18.3 | 3.99 ± 5.99 | 0.15 ± 0.39 | 1.0 ± 2.4 | 13.00 ± 0.00 | 3744 ± 0 |
| oracle (clairvoyant, not a policy) | — | -110.7 | -110.7 | 0.00 | 0.00 |  | 7.35 |  |
| one server all day | — | -198.6 | -382.9 | 99.59 | 75.28 |  | 1.00 |  |

**Table 10 — Change penalty and oscillation: balanced reward with w_chg 0.05 vs 0.2** (50 pooled test traces; agents: mean ± std over 3 training seeds. reversals = scaling actions that undo the previous step's change, per day; undone % = reversals / scaling actions. R balanced is the original objective; R balanced_chg the reward the second training optimised, derived exactly from the logged counts (Table A5).)

| agent | w_chg | scaling actions/day | reversals/day | undone next step % | R balanced | R balanced_chg | SLA % | dropped % | mean servers |
|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 127.7 ± 23.0 | 70.9 ± 20.1 | 48 ± 5 | -145.3 ± 4.3 | -164.4 ± 1.0 | 6.19 ± 2.52 | 2.98 ± 1.14 | 8.19 ± 0.42 |
| Q-Learning | 0.2 | 28.8 ± 2.5 | 7.2 ± 1.7 | 15 ± 4 | -140.6 ± 3.4 | -145.0 ± 3.3 | 4.05 ± 1.16 | 2.02 ± 0.99 | 8.69 ± 0.46 |
| DQN | 0.05 | 41.6 ± 7.8 | 2.5 ± 1.2 | 5 ± 2 | -129.6 ± 0.7 | -135.9 ± 0.5 | 3.53 ± 0.32 | 1.24 ± 0.05 | 8.06 ± 0.14 |
| DQN | 0.2 | 24.9 ± 4.2 | 0.6 ± 0.1 | 1 ± 0 | -132.1 ± 1.0 | -135.8 ± 1.1 | 4.72 ± 0.94 | 1.24 ± 0.03 | 8.06 ± 0.16 |
| CPU threshold (0.75 / 0.35) | — | 18.9 ± 22.2 | 0.7 ± 1.4 | 2 ± 4 | -153.5 ± 58.4 | -156.4 ± 59.0 | 1.74 ± 3.55 | 0.55 ± 1.26 | 10.20 ± 4.01 |

*Paired difference, w_chg 0.2 minus w_chg 0.05, same agent, on identical test traces (each side averaged over its 3 training seeds; mean [95 % t-interval] over 50 traces; for R balanced positive = the larger penalty is better):*

| agent | Δ scaling actions/day | Δ undone % | Δ R balanced | Δ SLA % | Δ dropped % | Δ mean servers |
|---|---|---|---|---|---|---|
| Q-Learning | -98.8 [-111.8, -85.9] | -33 [-37, -28] | +4.7 [-0.2, +9.5] | -2.15 [-3.71, -0.59] | -0.96 [-2.22, +0.30] | +0.50 [+0.27, +0.73] |
| DQN | -16.8 [-19.3, -14.3] | -4 [-5, -3] | -2.5 [-3.2, -1.8] | +1.18 [+0.93, +1.43] | +0.01 [-0.03, +0.05] | -0.00 [-0.04, +0.03] |

**Table A4 — Module 12 extras, every training seed** (all 50 test traces pooled; R own = return under the training preset, i.e. return_env)

| experiment | preset | seed | R own | R balanced | SLA % | mean servers | scaling actions/day | undone % | train s |
|---|---|---|---|---|---|---|---|---|---|
| q_learning_cost_leaning | cost_leaning | 0 | -130.6 | -141.0 | 6.24 | 8.01 | 96.8 | 44 | 204 |
| q_learning_cost_leaning | cost_leaning | 1 | -128.6 | -140.3 | 7.25 | 7.82 | 79.2 | 39 | 204 |
| q_learning_cost_leaning | cost_leaning | 2 | -130.5 | -142.7 | 7.58 | 7.94 | 76.7 | 41 | 205 |
| dqn_cost_leaning | cost_leaning | 0 | -124.9 | -142.2 | 10.15 | 7.37 | 26.6 | 2 | 166 |
| dqn_cost_leaning | cost_leaning | 1 | -122.7 | -133.3 | 5.89 | 7.62 | 44.7 | 5 | 198 |
| dqn_cost_leaning | cost_leaning | 2 | -122.9 | -135.6 | 7.34 | 7.50 | 43.8 | 5 | 196 |
| q_learning_balanced_chg | balanced_chg | 0 | -141.7 | -137.0 | 4.51 | 8.30 | 31.4 | 19 | 239 |
| q_learning_balanced_chg | balanced_chg | 1 | -145.0 | -141.1 | 4.91 | 8.58 | 26.5 | 13 | 240 |
| q_learning_balanced_chg | balanced_chg | 2 | -148.3 | -143.8 | 2.72 | 9.20 | 28.7 | 14 | 231 |
| dqn_balanced_chg | balanced_chg | 0 | -136.9 | -132.6 | 5.75 | 7.87 | 28.7 | 1 | 192 |
| dqn_balanced_chg | balanced_chg | 1 | -135.9 | -132.8 | 4.47 | 8.17 | 20.4 | 1 | 181 |
| dqn_balanced_chg | balanced_chg | 2 | -134.8 | -130.9 | 3.92 | 8.13 | 25.5 | 1 | 183 |

**Table A5 — Returns under the extra presets, derived from the logged counts, vs returns stored by the harness** (`autoscale_rl.extras.rescore`; every test episode of every policy; must be < 1e-9)

| check | episodes | max abs difference | ok |
|---|---|---|---|
| return_cost_focused (stored) vs rescored | 2450 | 9.9e-13 | yes |
| return_sla_focused (stored) vs rescored | 2450 | 8.7e-12 | yes |
| return_env of agents trained under cost_leaning vs rescored | 300 | 5.1e-13 | yes |
| return_env of agents trained under balanced_chg vs rescored | 300 | 9.7e-13 | yes |
