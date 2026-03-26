# Assignment 3 Implementation Handoff

## Current Branch

- Branch created for this work: `codex/a3-reinforce-handoff`

## What Was Implemented

### New source files

- `src/a3_boiler_env.py`
  - A3-only wrapper around `BoilerComplaintEnv`
  - Adds `reward_weights`
  - Preserves A2 logic when all weights are `1.0`
  - Emits telemetry for:
    - action cost
    - resolved complaints
    - sampled resolution hours
    - recurrences
    - grouped reward components

- `src/reinforce_agent.py`
  - REINFORCE with:
    - two-layer policy network
    - two-layer baseline network
    - Monte Carlo returns
    - entropy regularization
    - save/load helpers
    - training plots

- `src/run_a3.py`
  - Trains/evaluates REINFORCE
  - Loads or retrains DQN for comparison
  - Evaluates random baseline
  - Computes SHAP with fallback:
    - `shap.DeepExplainer`
    - then `shap.GradientExplainer`
  - Runs 15-point reward sweep
  - Computes Pareto frontier
  - Saves A3 artifacts to `results/`
  - Copies report artifacts to `report/latex-assignment-2/`

### Report updates

- `report/latex-assignment-2/main.tex`
  - Added:
    - `10. REINFORCE Implementation`
    - `11. Comparative Results`
    - `12. Shapley Feature Analysis`
    - `13. Reward Sensitivity & Pareto Frontier`
  - Updated conclusions
  - Added appendix listings for:
    - `a3_boiler_env.py`
    - `reinforce_agent.py`
    - `run_a3.py`
  - Added safe figure includes via `\safeincludegraphics`

### Dependency update

- `environment.yml`
  - Added `shap`

## Smoke-Run Outputs Currently Present

These are implementation-validation artifacts, not final assignment-grade results.

- `results/results_a3.json`
- `results/reinforce_training_curves_a3.png`
- `results/comparison_backtest_a3.png`
- `results/shap_summary_a3.png`
- `results/shap_bar_a3.png`
- `results/pareto_frontier_3d.png`
- `results/pareto_frontier_2d.png`

These were also copied into `report/latex-assignment-2/`.

## Current Smoke-Run Numbers

From the latest `results/results_a3.json`:

- `train_episodes = 1`
- `backtest_episodes = 1`
- REINFORCE backtest mean: `2303.6929584053983`
- DQN backtest mean: `1916.7887294536345`
- Random backtest mean: `-478.659030477355`
- SHAP top-5 features:
  - `n_recurrent`
  - `n_open`
  - `hour`
  - `rolling_24h`
  - `n_new`
- Pareto frontier points: `10`

## What Was Verified

- New Python files compile under the `rl-orie5570` conda env
- A short end-to-end REINFORCE/DQN/random run works
- SHAP path works after wrapping the baseline output for explainer compatibility
- Forced SHAP fallback path works
- 15-point reward sweep path runs and generates Pareto artifacts

## Audit Findings

Two independent audit passes were run after implementation.

### Main conclusion

The code path is implemented, but the assignment is **not fully satisfied yet** because the saved outputs are still smoke-test artifacts rather than full-budget results.

### High-priority gaps

1. `results/results_a3.json` currently reflects a smoke run with:
   - `train_episodes: 1`
   - `backtest_episodes: 1`
   rather than the intended:
   - `train_episodes: 200`
   - `backtest_episodes: 50`

2. The report text now describes the full A3 protocol, but the checked-in artifacts do not yet match that claim.

3. The report scaffolds the A3 sections, but it still needs actual A3 result values written into the prose/tables:
   - REINFORCE vs DQN vs Random numbers
   - explicit SHAP top-5 feature list
   - reward-sweep / Pareto summary

### Medium-priority gaps

1. The assignment line
   - “Select top 5 and experiment with different reward weightings”
   is only partially satisfied.
   The implementation computes the top-5 SHAP features and separately runs the reward-weight sweep, but it does not explicitly make the sweep a feature-specific second-stage experiment tied to those top-5 features.

2. The report PDF was not recompiled locally because no TeX engine is installed on this machine.
   Missing on PATH:
   - `lualatex`
   - `pdflatex`
   - `latexmk`

3. `report/latex-assignment-2/main.tex` still mentions an outdated branch name in the Source Code appendix.

## Important Workspace Notes

- There was an unrelated pre-existing edit in:
  - `llm_instructions/HANDOFF_A3.md`
- Do **not** overwrite or revert that unless the user explicitly asks.

- A generated cache directory exists:
  - `.mplconfig/`
  - This is not essential source code and probably should **not** be committed.

## Recommended Next Steps

1. Run the full Assignment 3 pipeline:

```bash
conda run -n rl-orie5570 python src/run_a3.py
```

This uses the intended defaults:
- `--train-episodes 200`
- `--backtest-episodes 50`
- seed `42`

2. Re-open `results/results_a3.json` and extract:
   - REINFORCE vs DQN vs Random summary numbers
   - SHAP top-5 features
   - notable Pareto configurations / frontier points

3. Update `report/latex-assignment-2/main.tex` so the A3 sections include concrete results, not just references to JSON artifacts.

4. Fix the stale branch reference in the Source Code appendix.

5. Compile the report once a TeX engine is available:

```bash
cd report/latex-assignment-2
lualatex main.tex
```

6. Decide what generated artifacts should actually be committed.
   The current ones are valid smoke-test artifacts, but they should ideally be replaced by full-run outputs before final submission.

## Suggested Commit Scope

Strong candidates to commit:

- `environment.yml`
- `src/a3_boiler_env.py`
- `src/reinforce_agent.py`
- `src/run_a3.py`
- `report/latex-assignment-2/main.tex`
- `report/latex-assignment-2/a3_boiler_env.py`
- `report/latex-assignment-2/reinforce_agent.py`
- `report/latex-assignment-2/run_a3.py`
- this handoff file

Use judgment on whether to commit generated smoke-test artifacts:

- `results/*.png`
- `results/results_a3.json`
- `report/latex-assignment-2/*.png`
- `report/latex-assignment-2/results_a3.json`

If the goal is a truthful handoff, either:
- replace them with full-run outputs first, or
- commit them only with a clear note that they are smoke-test artifacts.
