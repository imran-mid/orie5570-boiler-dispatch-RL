# Reinforcement Learning for NYC DOB Boiler Complaint Dispatch

**ORIE 5570 — Cornell Tech**

RL agents that learn optimal dispatch policies for NYC Department of Buildings (DOB) boiler complaints, modelled as a Markov Decision Process. The project spans two assignments: Assignment 2 implements and benchmarks tabular Q-learning and DQN; Assignment 3 adds REINFORCE, SHAP-based feature attribution, and a Pareto reward-sensitivity analysis.

Data: ~20,250 complaint records from NYC 311, January 2020 – March 2026. Train/test split at 31 December 2024.

**Repository:** [github.com/imran-mid/orie5570-boiler-dispatch-RL](https://github.com/imran-mid/orie5570-boiler-dispatch-RL)

---

## Assignment 2 Results

### Baseline (full state space, no weather)

| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random | −952 ± 292 | — |
| TD Q-Learning (12,607 states) | −1,475 ± 259 | −55% |
| **DQN** | **+1,866 ± 377** | **+296%** |

DQN converges to a near-singular scheduling policy (Schedule Inspection: 99% of actions). The TD agent fails to converge due to state space sparsity — each of 12,607 states receives fewer than 3 visits on average.

### State Space Optimisation (small-state TD)

Redesigning the state discretisation from 12,607 → 108 visited states (dropping `rolling_24h` and `borough`, coarsening bins to 3 levels) rescues the TD agent:

| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random | −989 ± 257 | — |
| TD Original (12,607 states) | −1,475 ± 259 | −55% |
| **TD Small State (108 states)** | **+314 ± 362** | **+132%** |
| DQN (unchanged) | +1,728 ± 571 | +275% |

The small-state TD agent converges to a proactive outreach policy (Outreach: 37%, Dispatch: 21%), complementing DQN's inspection-scheduling strategy.

### Weather Feature Investigation

Adding raw temperature features from Open-Meteo does not reliably improve performance and severely disrupts DQN's learned representations. Weather features are excluded from the recommended model.

| Method | Baseline | With Weather | Δ |
|--------|----------|-------------|---|
| Random | −952 ± 292 | −933 ± 245 | +19 |
| TD | −1,475 ± 259 | −949 ± 307 | +526 |
| DQN | +1,866 ± 377 | −4,060 ± 202 | −5,926 |

---

## Assignment 3 Results

### Policy Comparison (REINFORCE vs. DQN vs. Random)

| Agent | Backtest Reward | vs. Random | Speed (h) | Cost | Retention |
|-------|----------------|------------|-----------|------|-----------|
| Random | −984.2 ± 295.5 | — | 81.4 | 992.2 | 0.904 |
| DQN (A2 checkpoint) | +1,862.8 ± 336.8 | +289% | 113.4 | 644.2 | 0.920 |
| **REINFORCE** | **+1,925.1 ± 273.9** | **+296%** | 113.2 | 644.9 | 0.919 |

REINFORCE marginally outperforms DQN (+3.3%) with a tighter variance, but both converge to the same near-singular inspection policy (>99% action concentration). The longer remediation time for RL agents (113h vs 81h for random) reflects genuine multi-day inspection cycles, not worse performance — cost and retention metrics confirm better operational outcomes.

### SHAP Feature Attribution

Applied to the REINFORCE value network over 50 held-out episodes:

| Rank | Feature | Mean \|SHAP\| |
|------|---------|--------------|
| 1 | `n_open` | 27.915 |
| 2 | `rolling_24h` | 3.041 |
| 3 | `n_recurrent` | 1.738 |
| 4 | `hour` | 1.566 |
| 5 | `dow` | 0.526 |

`n_open` (total open backlog) accounts for ~80% of total feature importance — the agent is essentially a queue-length threshold rule.

### Pareto Frontier (reward weight sweep)

15 weight configurations across speed/cost/retention objectives produce a 12-point Pareto frontier. Key finding: reward design moves the operating point further than algorithm choice.

| Configuration | Speed (h) | Cost | Retention |
|--------------|-----------|------|-----------|
| Balanced (1,1,1) | 46.7 | 2157 | 0.921 |
| Speed-maximising (3,1,1) | 46.9 | 2156 | 0.921 |
| **Cost-penalising (1,2,1)** | **69.6** | **1726** | **0.980** |
| Degenerate do-nothing (1,1,3) | 0.0 | 0.0 | 0.849 |

The cost-penalising configuration delivers 20% lower cost and 6.4pp higher retention without any algorithm change.

---

## Setup

```bash
conda env create -f environment.yml
conda activate rl-orie5570
```

## Data

Download from [NYC Open Data — 311 Service Requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9):
- Filter: `Agency = DOB`, `Complaint Type = Boilers OR Boiler`
- Date range: 2020 to present
- Save as `data/311_Service_Requests_from_2020_to_Present_20260303.csv`

## Usage

**Assignment 2 — train both agents + generate all plots:**
```bash
python src/run_all.py
```

**Assignment 2 — weather feature investigation:**
```bash
python src/run_weather_investigation.py
```

**Assignment 3 — REINFORCE, SHAP, and Pareto sweep:**
```bash
python src/run_a3.py
```

---

## Project Structure

```
├── src/
│   ├── boiler_env.py                  # Gym-compatible MDP environment (A2)
│   ├── td_qlearning.py                # Tabular Q-learning with eligibility traces (A2)
│   ├── dqn_agent.py                   # DQN with experience replay and target network (A2)
│   ├── run_all.py                     # A2 training and evaluation harness
│   ├── run_weather_investigation.py   # Weather feature experiment (A2)
│   ├── weather_data.py                # Open-Meteo data fetcher (A2)
│   ├── a3_boiler_env.py               # A3 wrapper with reward weights and telemetry
│   ├── reinforce_agent.py             # REINFORCE with neural baseline (A3)
│   └── run_a3.py                      # A3 experiment harness (REINFORCE, SHAP, Pareto)
├── results/
│   ├── results_baseline_no_weather.json
│   ├── results_baseline_small_state.json
│   ├── results_weather_features.json
│   ├── results_a3.json
│   └── *.png                          # Training curves, comparisons, SHAP, Pareto plots
├── report/
│   ├── latex-assignment-2/            # Self-contained Overleaf build for A2
│   ├── assignment3/                   # Self-contained Overleaf build for A3
│   ├── ORIE5570_Boiler_RL_Report.pdf  # A2 compiled report
│   └── ORIE5570_A3_Report.pdf         # A3 compiled report
├── llm_instructions/                  # Handoff notes and assignment instructions
├── notebooks/
│   └── boiler_311_eda.ipynb
├── data/                              # Raw CSV (not tracked)
├── environment.yml
└── README.md
```

## MDP Formulation

- **State:** `(n_open, n_new, n_recurrent, rolling_24h, month, hour, dow, borough)` — 8-dimensional continuous (neural agents) or discretised (TD)
- **Actions:** Close / No Action · Refer to Other Agency · Pre-emptive Outreach · Schedule Inspection · Dispatch Immediately
- **Reward:** Per-action function of resolved vs. unresolved complaints with action-specific cost penalties
- **Episodes:** 200 training × ~200 timesteps (1 timestep = 1 complaint-day)
- **Train/test split:** January 2020 – December 2024 training / January 2025 – March 2026 held-out backtest
