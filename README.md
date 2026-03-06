# Reinforcement Learning for NYC DOB Boiler Complaint Dispatch

**ORIE 5570 — Assignment 2 | Cornell Tech**

RL agents that learn optimal dispatch policies for NYC Department of Buildings (DOB) boiler complaints, modelled as a Markov Decision Process. Implements tabular Q-learning with eligibility traces (TD) and a Deep Q-Network (DQN), trained on ~20,250 complaint records from January 2020 to March 2026 and backtested on a held-out 6-month test set.

## Results

### Baseline (full state space, no weather)

| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random Baseline | −952 ± 292 | — |
| TD Q-Learning (12,607 states) | −1,475 ± 259 | −55% |
| **DQN** | **+1,866 ± 377** | **+296%** |

DQN converges to a near-singular scheduling policy (Schedule Inspection: 99% of actions). The TD agent fails to converge due to state space sparsity — each of 12,607 states receives fewer than 3 visits on average during training.

### State Space Optimisation (small-state TD)

Redesigning the state discretisation from 12,607 → 108 visited states (dropping `rolling_24h` and `borough`, coarsening bins to 3 levels) rescues the TD agent:

| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random Baseline | −989 ± 257 | — |
| TD Original (12,607 states) | −1,475 ± 259 | −55% |
| **TD Small State (108 states)** | **+314 ± 362** | **+132%** |
| DQN (unchanged) | +1,728 ± 571 | +275% |

The small-state TD agent converges to a proactive outreach policy (Outreach: 37%, Dispatch: 21%), complementing DQN's inspection-scheduling strategy.

### Weather Feature Investigation

Adding raw temperature features (current, 24h proxy, 48h proxy) from Open-Meteo does not reliably improve performance:

| Method | Baseline Backtest | Weather Backtest | Δ |
|--------|------------------|-----------------|---|
| Random | −952 ± 292 | −933 ± 245 | +19 |
| TD Q-Learning | −1,475 ± 259 | −949 ± 307 | +526 |
| DQN | +1,866 ± 377 | −4,060 ± 202 | −5,926 |

Weather features are excluded from the recommended model. The month-based seasonality proxy in the baseline already captures the primary seasonal signal; raw temperature without normalisation severely disrupts DQN's learned representations.

## Setup

```bash
conda env create -f environment.yml
conda activate rl-orie5570
npm install  # for report generation
```

## Data

Download the dataset from [NYC Open Data — 311 Service Requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9):
- Filter: `Agency = DOB`, `Problem (formerly Complaint Type) = Boilers OR Boiler`
- Date range: 2020 to present
- Save as `data/311_Service_Requests_from_2020_to_Present_20260303.csv`

## Usage

**Train both agents + generate all plots:**
```bash
python src/run_all.py
```

**Run weather feature investigation:**
```bash
python src/run_weather_investigation.py
```

**Run individual components:**
```bash
# Train TD Q-Learning only
python src/td_qlearning.py

# Train DQN only
python src/dqn_agent.py

# EDA notebook
jupyter notebook notebooks/boiler_311_eda.ipynb
```

**Generate Word report:**
```bash
node report.js
```

## Project Structure

```
├── src/
│   ├── boiler_env.py                  # Gym-compatible MDP environment
│   ├── td_qlearning.py                # Tabular Q-learning with eligibility traces
│   ├── dqn_agent.py                   # DQN with experience replay and target network
│   ├── run_all.py                     # Training and evaluation harness
│   ├── run_weather_investigation.py   # Weather feature experiment
│   └── weather_data.py                # Open-Meteo data fetcher
├── results/
│   ├── results_baseline_no_weather.json
│   ├── results_baseline_small_state.json
│   ├── results_weather_features.json
│   └── *.png                          # Training curves and comparison plots
├── report/
│   ├── latex/                         # Self-contained Overleaf build (main.tex + assets)
│   ├── ORIE5570_Boiler_RL_Report.pdf
│   └── ORIE5570_Boiler_RL_Report_v3.docx
├── notebooks/
│   └── boiler_311_eda.ipynb
├── data/                              # Raw CSV (not tracked)
├── models/                            # Saved model weights
├── report.js                          # Node.js report generation script
├── environment.yml
└── README.md
```

## MDP Formulation

- **State (baseline):** `(n_open, n_new, n_recurrent, rolling_24h, season, hour, dow, borough)` — ~12,607 reachable states
- **State (small-state):** `(n_open, n_new, n_recurrent, season, hour, dow)` with 3-level bins — 108 visited states
- **Weather extension:** + current temperature, 24h mean temp proxy, 48h mean temp proxy
- **Actions:** Close / No Action, Refer to Other Agency, Pre-emptive Outreach, Schedule Inspection, Dispatch Immediately
- **Reward:** Per-action function of resolved vs. unresolved complaints, with action-specific cost penalties (dispatch: −1, close: −0.5 × unresolved)
- **Episodes:** 200 training episodes × ~200 timesteps (1 timestep = 1 day)
- **Train/Test split:** First ~5.5 years training / final 6 months held-out backtest
