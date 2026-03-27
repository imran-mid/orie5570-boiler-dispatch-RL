# Assignment 3 Report Bundle

This folder is the self-contained Assignment 3 report package.

Contents:

- `main.tex`
- all figure assets referenced by `main.tex`
- copied source files used in the appendix listings
- `results_a3.json`

Compile here when a TeX engine is available:

```bash
cd report/assignment3
lualatex main.tex
```

Notes:

- This folder is intentionally separate from `report/latex-assignment-2` so Assignment 2 remains unchanged.
- The bundle is generated from the authoritative `src/` and `results/` files and now reflects the full Assignment 3 run (`train_episodes=200`, `backtest_episodes=50`, `seed=42`).
- If you regenerate Assignment 3 from `src/run_a3.py`, the copied A3 source files and figures in this folder should refresh automatically.
