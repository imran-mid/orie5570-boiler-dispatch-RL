# Handoff Notes: ORIE 5570 Assignment 3


## What This Project Is

An RL assignment for Cornell Tech ORIE 5570. We model the NYC Department of Buildings (DOB) boiler complaint dispatch problem as an MDP and train agents to learn optimal response policies. Assignment 2 is complete. Assignment 3 builds directly on top of it.

**Data:** `data/311_Service_Requests_from_2020_to_Present_20260303.csv`
— 20,253 NYC DOB boiler complaints, January 2020 – March 2026.

---

## Assignment 3 Requirements (verbatim from `llm_instructions/a3_instructions.txt`)

> Use data from your assignment 2. This is the existing data we have in `/data`
> Implement REINFORCE with baseline as a two-layer neural network.
> Compare policy gradient vs. DQN on your problem.
> Housing Track: Calculate Shapley values for all features.
> Select top 5 and experiment with different reward weightings.
> Plot Pareto frontier showing tradeoffs between violation remediation speed, cost, and housing unit retention.
> Write down your methodology and results (2-3 pages). Use a similar format to the report already in `report`.

**Summary of deliverables:**
1. REINFORCE with neural network baseline — implemented and evaluated
2. Comparison table: REINFORCE vs. DQN vs. Random (same backtest protocol as A2)
3. Shapley values for all 8 state features
4. Top-5 feature selection based on Shapley values
5. Reward weight sensitivity experiment (vary weights, observe policy shift)
6. Pareto frontier plot (remediation speed vs. cost vs. housing unit retention)
7. 2–3 page report as a new section appended to the existing LaTeX document

---

## What Assignment 2 Produced (Current State)

### Final Results

**Baseline (full state space, no weather, seed=42):**
| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random | −952 ± 292 | — |
| TD Q-Learning (12,607 states) | −1,475 ± 259 | −55% |
| DQN | +1,866 ± 377 | +296% |

**Small-state TD (108 states — key A2 contribution):**
| Method | Backtest Reward | vs. Random |
|--------|----------------|------------|
| Random | −989 ± 257 | — |
| TD Small State | +314 ± 362 | +132% |
| DQN | +1,728 ± 571 | +275% |

**Weather features (negative result — excluded from final model):**
| Method | Backtest Reward | vs. Baseline DQN |
|--------|----------------|-----------------|
| DQN + weather | −4,060 ± 202 | −5,926 |

**Key A2 finding:** State space design matters more than algorithm choice for tabular RL. The same TD agent went from −55% to +132% over random purely by reducing the state space from 12,607 to 108 visited states (dropped `rolling_24h` and `borough`, coarsened bins to 3 levels).

### Action Distributions (Backtest)
| Agent | Close | Refer | Outreach | Schedule | Dispatch |
|-------|-------|-------|----------|----------|----------|
| TD small state | 8% | 17% | **37%** | 17% | 21% |
| DQN baseline | 0% | 1% | 0% | **99%** | 0% |

DQN = scheduling-dominant. TD small state = outreach-dominant. Both beat random. These are genuinely different policies worth comparing to REINFORCE.

---

## Codebase Structure

```
├── src/
│   ├── boiler_env.py                  # Gym environment — READ THIS FIRST
│   ├── td_qlearning.py                # Tabular Q(λ) — A2, keep as-is
│   ├── dqn_agent.py                   # DQN — A2, keep as-is
│   ├── run_all.py                     # A2 training harness
│   ├── run_weather_investigation.py   # A2 weather experiment
│   └── weather_data.py                # Open-Meteo fetcher
├── results/
│   ├── results_baseline_no_weather.json   # PRIMARY A2 baseline results
│   ├── results_baseline_small_state.json  # Small-state TD results
│   ├── results_weather_features.json      # Weather experiment results
│   └── *.png                              # All training/backtest plots
├── models/
│   ├── dqn_model_baseline_no_weather.pt   # Trained DQN weights (baseline)
│   ├── dqn_model_baseline_small_state.pt
│   ├── q_table_baseline_no_weather.pkl
│   └── q_table_baseline_small_state.pkl
├── report/
│   └── latex-assignment-2/            # Self-contained Overleaf build
│       └── main.tex                   # Full A2 report (LaTeX)
├── llm_instructions/
│   ├── CODEX_INSTRUCTIONS_Assignment_2.md  # A2 context (outdated results — ignore)
│   ├── a3_instructions.txt             # Raw A3 brief
│   └── HANDOFF_A3.md                   # This file
├── data/
│   └── 311_Service_Requests_from_2020_to_Present_20260303.csv
├── report.js                           # Node.js Word doc generator (A2 only)
└── environment.yml
```

---

## Environment: `boiler_env.py`

**Key interface — what you need to know to implement REINFORCE:**

```python
env = BoilerComplaintEnv(
    csv_path="data/311_Service_Requests_from_2020_to_Present_20260303.csv",
    train_end_date="2024-12-31",   # consistent with A2 — backtest on 2025+ data
    mode="train",                  # or "test" for backtest
    small_state=False,             # True = 108-state discretisation
)

obs, info = env.reset()           # obs is np.array of shape (8,) — continuous
obs, reward, terminated, truncated, info = env.step(action)  # action ∈ {0,1,2,3,4}
```

**State vector (8-dim, continuous):**
`[n_open, n_new, n_recurrent, rolling_24h, month, hour, dow, borough_idx]`

**Actions:**
- 0 = Dispatch Immediately
- 1 = Schedule Inspection
- 2 = Refer to Other Agency
- 3 = Close / No Action
- 4 = Pre-emptive Outreach

**Reward:** Per-action function of resolved vs. unresolved complaints, with action-specific cost penalties. See `boiler_env.py` `step()` for exact formula.

**Important:** Each episode is one full day (or one simulation run); `terminated` fires at episode end. The environment handles its own data sampling from the CSV. No manual data loading needed.

---

## Implementation Guide: Assignment 3

### 1. REINFORCE with Baseline

The assignment specifies "REINFORCE with baseline as a two-layer neural network." This is the vanilla policy gradient with a learned value baseline to reduce variance.

**Architecture to implement:**
```python
# Policy network (actor) — outputs action probabilities
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim=8, n_actions=5, hidden_dim=128):
        # Two-layer MLP → softmax
        # Input: state vector (8-dim)
        # Output: action probability distribution (5-dim)

# Baseline network (critic) — outputs state value estimate
class BaselineNetwork(nn.Module):
    def __init__(self, state_dim=8, hidden_dim=128):
        # Two-layer MLP → scalar value
        # Input: state vector (8-dim)
        # Output: V(s) scalar
```

**REINFORCE update rule:**
```
G_t = sum_{k=t}^{T} γ^(k-t) * r_k          # Monte Carlo return
δ_t = G_t - V(s_t)                           # advantage (baseline-corrected)
∇θ J = δ_t * ∇θ log π(a_t | s_t)            # policy gradient
∇φ L = (G_t - V(s_t))²                       # baseline MSE loss
```

**Suggested hyperparameters (starting point):**
- `lr_policy = 1e-3`, `lr_baseline = 5e-4`
- `gamma = 0.99`
- `hidden_dim = 128` (to match DQN for fair comparison)
- 200 episodes (to match A2 training budget)
- Entropy regularisation coefficient `β = 0.01` (prevents premature convergence)

**File to create:** `src/reinforce_agent.py` — follow same structure as `dqn_agent.py` (class-based, `train()` method, `backtest()` method, saves results JSON in the same format as A2).

**Results JSON format** (must match A2 format so the report can read it):
```json
{
  "reinforce": {
    "eval_mean": ..., "eval_std": ...,
    "backtest_mean": ..., "backtest_std": ...,
    "backtest_actions": {"Dispatch Immediately": N, ...}
  },
  "random": { "backtest_mean": ..., "backtest_std": ... },
  "summary": { "reinforce_improvement_pct": ... }
}
```

### 2. Shapley Values

Use `shap` library with the trained REINFORCE policy network (or DQN — either works, but REINFORCE is more interpretable since it outputs a probability distribution).

```python
import shap
# Wrap the policy network as a function that takes a matrix of states
# and returns expected reward (use V(s) from the baseline network, or
# run a short rollout from each state)
explainer = shap.DeepExplainer(model, background_data)
shap_values = explainer.shap_values(test_states)
```

Feature names for the plot: `['n_open', 'n_new', 'n_recurrent', 'rolling_24h', 'month', 'hour', 'dow', 'borough_idx']`

Select the top 5 features by mean |SHAP value|.

### 3. Reward Weight Experiment

The current reward function in `boiler_env.py` has hardcoded weights. Add a `reward_weights` parameter to `BoilerComplaintEnv.__init__()` and retrain REINFORCE with varied weights. Track:
- **Remediation speed**: avg days to close a complaint
- **Cost**: total dispatch/inspection costs incurred
- **Housing unit retention**: proxy = % of complaints resolved before recurrence

Plot these three as a Pareto frontier (2D projections or a 3D scatter). Vary at minimum 5–6 weight combinations.

### 4. Run Script

Create `src/run_a3.py` following the same pattern as `run_all.py`. It should:
1. Train REINFORCE (seed=42, same as A2)
2. Backtest REINFORCE alongside DQN baseline and Random
3. Compute Shapley values
4. Run reward weight sweep
5. Save all results to `results/results_a3.json`
6. Generate all plots to `results/`

---

## Report

**Format:** Add a new section to the existing LaTeX document. Do NOT create a separate document.

**Location of LaTeX source:** `report/latex-assignment-2/main.tex`

**Compile with:** `lualatex main.tex` (not pdflatex — the Python source files in the appendix contain UTF-8 characters)

**Target length:** 2–3 pages (as per brief), structured as:
- Section 10: REINFORCE Implementation
- Section 11: Comparative Results (REINFORCE vs DQN vs Random)
- Section 12: Shapley Feature Analysis
- Section 13: Reward Sensitivity & Pareto Frontier
- Update Section 9 (Conclusions) to reference A3 findings

**Style conventions from A2 report (match these exactly):**
- Tables use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`)
- Figures use `[H]` float and `\caption{...}\label{fig:...}`
- Section headings are `\section{N. Title}` (numbered manually)
- Colour for headings: `headblue` (already defined as `RGB{31,73,125}`)
- No bullet lists — use prose or `\begin{itemize}[nosep]`
- All figures go in `report/latex-assignment-2/` alongside the .tex

---

## Conventions & Gotchas

- **Seed:** Always use `seed=42` for reproducibility and fair comparison with A2
- **Backtest protocol:** Same as A2 — set `mode="test"` on the environment, run 50 episodes, report mean ± std reward
- **File paths:** All src files import the env as `from boiler_env import BoilerComplaintEnv` — run scripts from `src/` or add the path
- **GPU:** `dqn_agent.py` uses `torch.device("cuda" if torch.cuda.is_available() else "cpu")` — REINFORCE should do the same
- **Results format:** Keep all JSON results in `results/` with descriptive filenames (`results_a3.json`, etc.)
- **Model weights:** Save REINFORCE policy and baseline networks to `models/` as `.pt` files
- **Don't modify A2 code** — `boiler_env.py`, `td_qlearning.py`, `dqn_agent.py`, `run_all.py` should remain unchanged so A2 results stay reproducible

---

## Quick Sanity Check

Before implementing, confirm the environment works:
```bash
cd src
python -c "
from boiler_env import BoilerComplaintEnv
env = BoilerComplaintEnv('data/311_Service_Requests_from_2020_to_Present_20260303.csv')
obs, _ = env.reset()
print('State shape:', obs.shape)   # should be (8,)
obs, r, done, _, _ = env.step(1)
print('Reward:', r, 'Done:', done)
"
```

---

## Git

- **Current branch:** `main` (weather investigation already merged — single linear history)
- Create a new branch for A3 work: `git checkout -b a3/reinforce`
- Remote: GitHub repo (set up during A2 handoff — check `git remote -v`)
