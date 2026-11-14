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
| Config (`autoscale_rl/config.py`) | Done |
| Workload scenarios (`autoscale_rl/workloads.py`) | Done |
| Simulator, reward, observation, env | Next |
| Baselines, evaluation, agents, experiments | Planned |

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
python -m pytest -q                  # all tests
python scripts/plot_workloads.py     # saves results/figures/workloads.png
python scripts/plot_workloads.py --seed 3 --days 2 --out results/figures/workloads_2d.png
```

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

## Attribution

Parts of this project reference or adapt
[rah-ds/Cloud-Autoscaling-using-RL](https://github.com/rah-ds/Cloud-Autoscaling-using-RL)
(MIT License). See `THIRD_PARTY_NOTICES.md` and `CONTRIBUTIONS.md`.
