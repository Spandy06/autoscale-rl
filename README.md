# Cloud Autoscaling Using Reinforcement Learning

CSCI 5933 (Reinforcement Learning) MS course project — Spandana Erukulla.

An RL agent decides each step whether to **scale up, scale down, or hold** the
number of servers in a **simulated** cloud cluster, balancing infrastructure
cost against SLA violations. Q-Learning and DQN are compared with a
CPU-threshold baseline across several workload scenarios, including scenarios
held out from training. No real cloud resources or paid services are used.

## Status

| Module | Status |
|---|---|
| Config (`config.py`, `configs/default.yaml`) | Done (single merged config since Module 5) |
| Workload scenarios (`workloads.py`) | Done |
| Cluster simulator, reward function (`simulator.py`, `reward.py`) | Done |
| Gymnasium env, observation, Q-Learning discretiser (`env.py`, `env_config.py`, `observation.py`) | Done |
| Baselines and evaluation harness (`policies/`, `evaluation.py`) | Done |
| Q-Learning agent and training loop (`agents/q_learning.py`, `training.py`) | Done (Module 6) |
| DQN agent (`agents/dqn.py`, `agents/dqn_config.py`) | Done (Module 7) |
| Experiment runner + unseen-workload test (`experiments.py`, `configs/experiments.yaml`) | Done (Module 8) |
| Reward-design study (`reward_study.py`, 4 registry entries) | Done (Module 9) |
| Final figures and consolidated results (`report.py`, `make_report_figures.py`) | Done (Module 10) |
| Module 12 extras: cost-leaning preset (λ 0.5), change penalty w_chg 0.2 (`extras.py`, `configs/extras.yaml`, `configs/experiments_extras.yaml`) | Done (Module 12) |
| Final report | Done |

## Setup

Tested with **Python 3.11.9** on macOS.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the exact package versions used for all experiments.

On an Intel Mac the `rl` extra pins `numpy<2` and `pandas<3` (torch 2.2.2 is the last Intel-Mac
build and needs NumPy 1.x). `config` and `workloads` work without the `rl` extra.

## Run

```bash
python -m pytest -q                       # all tests (488)
python scripts/plot_workloads.py          # workload figure + statistics (Module 2)
python scripts/check_simulator.py         # simulator / reward-preset calibration (Module 3)
python scripts/check_env.py               # env checks, reference rollouts, figures (Module 4)
python scripts/evaluate_baselines.py      # baselines on held-out eval traces: tables + figures (Module 5)
python scripts/tune_q_learning.py         # gamma sweep on validation seeds (Module 6, ~3-7 min)
python scripts/train_q_learning.py --time-bins 1 4   # train 3 seeds, test vs baselines, tables I-M + 6 figures (Module 6)
python scripts/tune_dqn.py                # DQN lr x gamma sweep on validation seeds (Module 7)
python scripts/train_dqn.py --eval-every 50          # train DQN 3 seeds; test vs Q-Learning + baselines, tables P-V + 6 figures (Module 7; needs Module 6 agents)
python scripts/run_experiments.py --list             # experiment registry (configs/experiments.yaml) and progress (Module 8)
python scripts/run_experiments.py --jobs 4           # train + test every registry experiment -> results/experiments/<id>/ (resumable)
python scripts/report_unseen.py                      # unseen-workload tables 8.1-8.5 + figures 8.1-8.3 (Module 8)
python scripts/run_experiments.py --jobs 4 --only q_learning_cost_focused dqn_cost_focused q_learning_sla_focused dqn_sla_focused
python scripts/report_reward_study.py                # reward-design study tables 9.1-9.7 + figures 9.1-9.3 (Module 9)
python scripts/run_experiments.py --config configs/extras.yaml --registry configs/experiments_extras.yaml --no-baselines --jobs 4
python scripts/make_report_figures.py                # report figures 1-10, tables 1-10 + A1-A5, consistency and quoted-number checks (Modules 10, 12)
```

## Experiments

`configs/experiments.yaml` lists experiments: agent (`q_learning` | `dqn`) × reward preset ×
held-out scenarios (`exclude_scenarios`) × training seeds. `run_experiments.py` trains each seed,
saves the agent, re-loads it and evaluates it on the test traces with the evaluation harness, and
writes `results/experiments/<id>/` (an id whose spec or config changed is refused unless `--force`;
finished seeds are kept, so a run resumes). The baselines, including a static baseline fitted
without the held-out scenario, go to `results/experiments/_baselines/`. A held-out scenario is
never used for training *or* validation, only for testing.

The reward-design study (Module 9) is the same agents trained on all scenarios under each preset
(`cost_focused`, `balanced`, `sla_focused`; only λ = `w_sla` = `w_drop` changes, hyper-parameters
fixed). `report_reward_study.py` re-scores every test rollout under every preset (cross-scoring
table) and checks that the YAML presets equal the code presets used for re-scoring.

Module 12 extras (`configs/experiments_extras.yaml`) train the same agents under two more presets:
`cost_leaning` (λ 0.5) and `balanced_chg` (balanced with `w_chg` 0.2). They run with
`configs/extras.yaml`, an overlay (`extends: default.yaml`) that only adds the two presets, so
`configs/default.yaml` — whose `reward` section is part of every registry fingerprint — is unchanged and
the 10 registry experiments are not retrained (`run_experiments.py --list` shows `spec=same`).
`--no-baselines` leaves `_baselines/` untouched. Returns of every policy under the extra presets are
derived exactly from the logged counts (`autoscale_rl.extras.rescore`, checked in Table A5).

Generated tables, traces and figures go to results/ (the versions used in the report are included in the repo; see Results).

## Report figures and consolidated results

`make_report_figures.py` (Module 10) rebuilds the report's 9 figures and 8 tables from `results/experiments/` in one
style and numbering, without training or loading any agent, and writes them to `results/report/`
(`figures/fig01_*.png` … `fig09_*.png`, `captions.md`, `report_tables.md`, `tables/*.csv`). It also checks that the
regenerated numbers equal the tables of Modules 5–9 in `results/tables/` (Table A2) and that every number quoted in
the feature reports, listed in `configs/report_claims.yaml`, is reproduced at its printed precision (Table A3); it exits
with status 1 if either check fails. When the Module 12 extras have run it adds Tables 9–10, A4–A5 and Figure 10;
Tables 1–8 and A1–A3 do not depend on them.

## Configuration

`configs/default.yaml` holds every setting: `seed`, `cluster`, `workload`, `simulator`, `reward`
(three presets), `env`, `baselines`, `evaluation`, `q_learning`, `training`, `dqn`. `autoscale_rl.config.load_config(path)` validates it
(unknown keys and inconsistent values raise). A config file may start with `extends: <file>` to load
another config and override or add keys (deep merge; used by `configs/extras.yaml`).

## Evaluating a policy

Any object with `act(obs, info) -> action` (and optionally `reset(info)`) can be evaluated:

```python
from autoscale_rl.config import load_config
from autoscale_rl.env import env_from_config
from autoscale_rl.evaluation import evaluate, summarize
from autoscale_rl.policies import make_baselines

cfg = load_config("configs/default.yaml")
env = env_from_config(cfg)
res = evaluate(make_baselines(cfg)["threshold"], env, cfg.evaluation.scenarios, cfg.evaluation.seeds)
print(summarize(res.episodes)[["scenario", "sla_pct_mean", "mean_servers_mean", "return_balanced_mean"]])
```

## Seeds

| Purpose | Seeds |
|---|---|
| Training traces | drawn by the env from `[0, 2**30)` after `env.reset(seed=training_seed)` |
| Validation (learning curves, hyper-parameter choice) | `2**30 + 2**20 + i` (`training.validation_seeds`) |
| Test (every reported result) | `2**30 + i` (`workloads.eval_seeds`) |

## Workload scenarios

Traces are request rates (req/s) at 5-minute steps; one episode is one
simulated day (288 steps) starting at 00:00.

| Scenario | Shape |
|---|---|
| `steady` | Constant level with autocorrelated noise |
| `gradual` | Linear ramp up or down over the episode |
| `spike` | Low baseline with sudden short bursts (flash crowds) |
| `peak` | Daily cycle (evening peak) plus a sale-event surge |
| `low` | Low constant demand |

```python
import numpy as np
from autoscale_rl.workloads import generate_workload, sample_training_workload, eval_seeds

demand = generate_workload("peak", seed=7)                    # ndarray, shape (288,)
rng = np.random.default_rng(0)
sample = sample_training_workload(rng, exclude=["spike"])     # hold out "spike"
test = [generate_workload("spike", seed=s) for s in eval_seeds(10)]
```

Every trace is capped below the demand the cluster can serve at maximum size
without an SLA violation, so violations always reflect policy decisions.

## Results

`results/` contains the outputs used in the final presentation. They are included so results can be inspected without re-running anything:

| Path | Contents |
|---|---|
| `results/experiments/` | One folder per agent and reward configuration, with per-seed training history, validation, episode metrics, test traces and trained agents (`q_table.npz` / `q_network.pt`) |
| `results/figures/` | Figures from each module (learning curves, policies, rollouts, trade-offs) |
| `results/report/` | Final report figures and `captions.md` |
| `results/tables/` | Summary tables (CSV and Markdown) |
| `results/traces/`, `results/agents/` | Rollout traces and saved agents from earlier modules |

Re-running the scripts in `scripts/` regenerates these files. For example, `python scripts/make_report_figures.py` rebuilds the report figures from `results/`. Seeds are fixed, so regenerated numbers should match the included ones.

