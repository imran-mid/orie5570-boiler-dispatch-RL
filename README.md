# Reinforcement Learning for NYC 311 Boiler Complaint Response

**ORIE 5570 — Assignment 2 | Cornell Tech**

RL agent that models how a rational DOB (Department of Buildings) manager should optimally respond to NYC 311 boiler complaints. Implements both Tabular TD Q-Learning and DQN with Priority Replay, trained on hourly complaint data from 2020–2024 and backtested on 2025–2026.

## Results

| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random Baseline | −940 ± 264 | — |
| TD Q-Learning | −4,333 ± 198 | −361% |
| **DQN (Priority Replay)** | **+699 ± 316** | **+174%** |

The DQN agent learns to favour scheduled inspections (78%) over passive closure (0%), discovering that the short-term savings of doing nothing are never worth the downstream backlog and recurrence penalties.

## Setup

```bash
conda env create -f environment.yml
conda activate rl-orie5570
npm install
```

## Data

Download the dataset from [NYC Open Data — 311 Service Requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9):
- Filter: `Agency = DOB`, `Problem (formerly Complaint Type) = Boilers OR Boiler`
- Date range: 2020 to present
- Save as `311_Service_Requests_from_2020_to_Present_20260303.csv` in the project root

## Usage

**Run everything (train both agents + generate comparison plots):**
```bash
python src/run_all.py
```

**Run weather feature investigation (baseline vs weather-enriched state):**
```bash
python src/run_weather_investigation.py
```

This pulls/uses hourly NYC weather data from Open-Meteo and writes:
- `results/results_baseline_no_weather.json`
- `results/results_weather_features.json`
- `results/weather_investigation.json`
- `results/weather_investigation_backtest.png`

**Run individual components:**
```bash
# EDA notebook
jupyter notebook boiler_311_eda.ipynb

# Train only TD Q-Learning
python src/td_qlearning.py

# Train only DQN
python src/dqn_agent.py
```

## Project Structure

```
├── boiler_env.py              # Gymnasium custom environment (hourly MDP)
├── td_qlearning.py            # Tabular Q-Learning with ε-greedy
├── dqn_agent.py               # DQN with experience replay + priority replay
├── run_all.py                 # Master runner: trains both, generates plots
├── boiler_311_eda.ipynb       # Exploratory data analysis & visualizations
├── ORIE5570_Boiler_RL_Report.docx  # Full report with tables and figures
├── results.json               # Numerical results from experiments
├── td_training_curves.png     # TD training progress
├── dqn_training_curves.png    # DQN training progress
├── comparison_training.png    # Side-by-side training comparison
├── comparison_backtest.png    # Backtest results comparison
└── README.md
```

## MDP Formulation

- **State:** (n_open, n_new, n_recurrent, rolling_24h, month, hour, dow, borough)
- **Weather extension (investigation):** + current temperature, + next-24h mean temp proxy, + next-48h mean temp proxy
- **Actions:** Dispatch, Schedule, Refer, Close, Pre-emptive Outreach
- **Reward:** +10 per resolution, +3 fast-resolution bonus, −cost per complaint processed, −log backlog penalty (×2 in winter), −2 per recurrence
- **Timestep:** 1 hour
- **Train/Test Split:** 2020–2024 / 2025–2026
