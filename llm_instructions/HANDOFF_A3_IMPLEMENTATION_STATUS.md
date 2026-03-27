# Assignment 3 Implementation Status

## Status

Assignment 3 is now implemented and refreshed with full-budget artifacts.

The authoritative code path is:

- `src/a3_boiler_env.py`
- `src/reinforce_agent.py`
- `src/run_a3.py`

The self-contained report bundle is:

- `report/assignment3/`

## Final Run Configuration

The final Assignment 3 artifacts were regenerated with:

- `train_episodes = 200`
- `backtest_episodes = 50`
- `seed = 42`
- training split end date `2024-12-31`

## Final Headline Results

From `results/results_a3.json`:

- REINFORCE backtest reward: `1925.1081966944353 ± 273.89016248956955`
- DQN backtest reward: `1862.7729184507486 ± 336.812210570975`
- Random backtest reward: `-984.1814715827702 ± 295.5406714219612`
- REINFORCE improvement vs random: `+295.6050029674362%`
- DQN improvement vs random: `+289.2712850461429%`

Held-out operational metrics:

- REINFORCE:
  - remediation speed `113.17797260916866`
  - cost `644.9099999999979`
  - housing retention `0.9194079383077832`
- DQN:
  - remediation speed `113.421455513107`
  - cost `644.171999999998`
  - housing retention `0.9199379905109137`

## SHAP Summary

Top-5 features by mean absolute SHAP value:

1. `n_open` (`27.91508480667835`)
2. `rolling_24h` (`3.0405912977294065`)
3. `n_recurrent` (`1.738113706393051`)
4. `hour` (`1.5659211546862934`)
5. `dow` (`0.5263132078462149`)

Interpretation:

- The learned value function is dominated by backlog pressure and recent demand.
- Chronic-building risk is the strongest non-volume signal.
- Timing variables matter, but they are secondary to queue conditions.

## Reward Sweep / Pareto Summary

The 15-point reward sweep is complete.

- tested configurations: `15`
- Pareto frontier points: `12`

Notable frontier configurations:

- Highest reward:
  - weights `(3.0, 1.0, 1.0)`
  - reward `31760.97499184993`
  - remediation speed `46.91041331759466`
  - cost `2156.02`
  - housing retention `0.9208863511883684`

- Highest retention frontier point:
  - weights `(1.0, 2.0, 1.0)`
  - reward `-3808.5288165458337`
  - remediation speed `69.64157325917935`
  - cost `1725.839999999953`
  - housing retention `0.9799407047067409`

- Degenerate low-cost frontier corner:
  - weights `(1.0, 1.0, 3.0)`
  - reward `-10603.310113099487`
  - remediation speed `0.0`
  - cost `0.0`
  - housing retention `0.8494721312188857`
  - this survives the Pareto filter numerically but corresponds to an operationally poor near-no-action policy

## Report Status

`report/assignment3/main.tex` has been updated to:

- use the full-run Assignment 3 numbers
- include explicit REINFORCE vs DQN vs Random comparison text/table
- include the SHAP top-5 feature ranking
- include a concrete Pareto summary and trade-off discussion
- remove stale source-bundle wording
- keep the report bundle self-contained

`report/assignment3/README.md` now reflects that the bundle is generated from the full Assignment 3 run rather than smoke-test artifacts.

## Synced Artifacts

The following were refreshed in both `results/` and `report/assignment3/`:

- `results_a3.json`
- `reinforce_training_curves_a3.png`
- `comparison_backtest_a3.png`
- `shap_summary_a3.png`
- `shap_bar_a3.png`
- `pareto_frontier_3d.png`
- `pareto_frontier_2d.png`

The copied `report/assignment3/run_a3.py` is now synced from `src/run_a3.py` and points to `report/assignment3` rather than `report/latex-assignment-2`.

## Verification Completed

- `src/run_a3.py`, `src/reinforce_agent.py`, and `src/a3_boiler_env.py` compile with `py_compile`
- full-run `results/results_a3.json` now reports `train_episodes = 200` and `backtest_episodes = 50`
- SHAP output includes all features and exports exactly 5 ranked top features
- reward sweep includes 15 rows and a non-empty Pareto frontier
- report bundle artifacts are refreshed from the authoritative outputs

## Remaining Environment Limitation

The report source is updated, but PDF compilation could not be verified locally because no TeX engine is installed on this machine.
Missing on PATH:

- `lualatex`
- `pdflatex`
- `latexmk`

If PDF verification is needed later, compile from `report/assignment3/` once a TeX toolchain is available.

## Workspace Notes

- There is an unrelated pre-existing edit in `llm_instructions/HANDOFF_A3.md`; it was left untouched.
- `.mplconfig/` is a generated cache directory and is not necessary source material.
