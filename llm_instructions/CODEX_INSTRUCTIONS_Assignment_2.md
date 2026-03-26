# Codex Handoff: ORIE 5570 Boiler RL Assignment

## What This Is

A reinforcement learning assignment for Cornell Tech's ORIE 5570 (Reinforcement Learning / Operations Research). We built an RL agent that models how a rational NYC Department of Buildings (DOB) manager should optimally respond to 311 boiler complaints.

**Problem type:** Boilers (Boiler - Defective/Inoperative/No Permit)
**Data:** 20,253 complaints from NYC Open Data (Jan 2020 – Mar 2026)

## Assignment Requirements (from the professor)

1. Use RL (TD and DQN) to model how a rational DOB manager should optimally respond to:
   - a brand-new complaint
   - a recurrent complaint
   - frequency of complaints within a given neighborhood
2. Train on hourly data for boiler complaints
3. Backtest findings on historical data
4. Write a report with all relevant tables
5. Outline how the government should optimally respond (RL-driven policy recommendations)

## What's Already Done

### Code (all working, all tested)

- **`boiler_env.py`** — Custom Gymnasium environment. Hourly timestep MDP. Arrival rates sampled from empirical data distribution by (month, hour). State: 8-dim vector `(n_open, n_new, n_recurrent, rolling_24h, month, hour, dow, borough_idx)`. Actions: Dispatch(0), Schedule(1), Refer(2), Close(3), Pre-empt(4). Reward: +10 per resolution, +3 fast bonus, -cost per complaint processed, -0.3*log(1+backlog) penalty (×2 winter), -2 per recurrence. Has `get_discretized_state()` for tabular TD.

- **`td_qlearning.py`** — Tabular Q-Learning. ε-greedy, α=0.1, γ=0.99, ε decays 1.0→0.05. ~2,000 states visited. Currently **underperforms random** because discretization loses too much information. This is documented and analyzed in the report as a meaningful comparison point.

- **`dqn_agent.py`** — DQN with Priority Replay. 3-layer MLP (128→128→64→5), 26K params. Experience replay (50K buffer), target network (τ=0.005 soft update), priority replay (α=0.6). **Beats random by +174% on backtest.** Learns to mostly Schedule (78%), never Close (0%).

- **`run_all.py`** — Master script. Trains both agents, evaluates on train data, backtests on 2025+ data, generates comparison plots, saves results.json.

- **`boiler_311_eda.ipynb`** — EDA notebook with 8 sections of visualizations (temporal patterns, geographic distribution, resolution analysis, recurrence, neighborhood frequency, backlog dynamics, feature engineering summary).

### Report (`ORIE5570_Boiler_RL_Report.docx`)

7 sections + 2 appendices. Generated via `report.js` (docx-js). Contains:
1. Introduction
2. Data Description (characteristics table, limitations/assumptions)
3. MDP Formulation (state space table, Markov justification, discretization, action space table, reward function)
4. Implementation (environment, TD, DQN)
5. Results (reward tuning story, comparison table, figures, analysis)
6. Policy Recommendations (5 subsections)
7. Future Work

### Outputs / Artifacts
- `results.json` — all numerical results
- `td_training_curves.png`, `dqn_training_curves.png` — individual training plots
- `comparison_training.png`, `comparison_backtest.png` — side-by-side comparisons
- `q_table.pkl` — serialized Q-table
- `dqn_model.pt` — serialized DQN weights

### Key Results

| Method | Backtest Reward | vs Random |
|--------|----------------|-----------|
| Random | −940 ± 264 | — |
| TD Q-Learning | −4,333 ± 198 | −361% |
| DQN (Priority) | +699 ± 316 | **+174%** |

## Known Issues & What Could Be Improved

### TD Q-Learning underperforms
The tabular agent converges to Close/Refer (cheap but ineffective). Root cause: discretization bins n_open into 5 coarse buckets, losing the gradient that tells the agent "backlog is growing fast." Possible fixes:
- Finer discretization (more bins, especially for n_open and rolling_24h)
- Linear function approximation (tile coding or linear TD)
- TD(λ) with eligibility traces
- State aggregation that preserves the backlog gradient

### Reward function was iteratively tuned
v1 had fixed per-step costs and linear backlog penalty → both agents learned to be cheap. v2 (current) uses per-complaint costs and log backlog. The report documents this process. Further sensitivity analysis on reward weights would strengthen the paper.

### Missing data enrichment
- **Temperature data** — Month is a proxy but actual hourly temps from Weather Underground would improve winter episode predictions
- **PLUTO building metadata** — Building age, boiler type → risk-based prioritization
- **DOB inspection data** — Would provide ground-truth action labels instead of inferring from resolution descriptions

### Environment simplifications
- Agent takes one action type per hour for ALL new complaints (no per-complaint decisions)
- No capacity constraints (unlimited inspectors)
- No travel time/cost between locations
- Borough is sampled stochastically rather than tracking per-zip state

## File Dependencies

```
run_all.py
├── boiler_env.py          (imported by both agents)
├── td_qlearning.py        (imports boiler_env)
└── dqn_agent.py           (imports boiler_env, requires torch)
```

The CSV must be in the same directory as the Python files: `311_Service_Requests_from_2020_to_Present_20260303.csv`

## Python Dependencies

```
gymnasium numpy pandas matplotlib seaborn torch
```

## How to Run

```bash
# Full experiment (both agents + plots + results.json)
python run_all.py

# Individual
python td_qlearning.py
python dqn_agent.py
python boiler_env.py  # sanity check
```

## Report Regeneration

The .docx is generated by `report.js` using the `docx` npm package. To rebuild:
```bash
npm install docx
node report.js
```
The .js reads the .png files from the current directory and embeds them as figures.

## What Codex Should Focus On

Depending on what the user asks, here are the most impactful next steps:

1. **Fix TD Q-Learning** — This is the biggest gap. The assignment requires both TD and DQN. TD should at least match random. Try finer discretization or linear function approximation.

2. **Add temperature data** — The slides explicitly suggest this. Weather Underground has historical hourly temps for NYC. Add a `temperature` feature to the state vector and retrain.

3. **Improve the environment** — Per-zip tracking instead of a single aggregate state. Capacity constraints. Travel costs.

4. **More training** — DQN was only trained for 150 episodes due to time constraints. 500+ episodes with lower learning rate would likely improve convergence.

5. **Report polish** — Add more figures from the EDA notebook into the report. Expand the backtesting analysis. Add a table showing the learned DQN policy per season.

6. **Sensitivity analysis** — Vary reward weights and show how the learned policy changes. This would be a strong addition to the report.
